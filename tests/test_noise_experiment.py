"""Focused tests for reproducible noisy calibration experiments."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibrax"))

from data_gen import generate_scene
from geometry import NOMINAL_TRANSFORM, lidar_to_camera_transform
from noise_experiment import (
    EXPERIMENT_INITIAL_PARAMETERS,
    NOISE_LEVELS_PX,
    NOISE_RANDOM_SEED,
    add_gaussian_image_noise,
    pose_recovery_errors,
    run_noise_robustness_experiment,
)
from optimizer import calibrate_extrinsics


class NoiseExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = generate_scene()
        indices = np.linspace(
            0, len(cls.scene["pixels"]) - 1, 320, dtype=int
        )
        cls.points = cls.scene["lidar_correspondences"][indices]
        cls.clean_pixels = cls.scene["pixels"][indices]

    def test_zero_noise_matches_clean_calibration(self) -> None:
        clean = self.clean_pixels
        zero_noise = add_gaussian_image_noise(clean, 0.0)
        np.testing.assert_array_equal(zero_noise, clean)
        clean_fit = calibrate_extrinsics(
            self.points, clean, EXPERIMENT_INITIAL_PARAMETERS
        )
        zero_noise_fit = calibrate_extrinsics(
            self.points, zero_noise, EXPERIMENT_INITIAL_PARAMETERS
        )
        self.assertAlmostEqual(clean_fit["final_rmse"], zero_noise_fit["final_rmse"])
        np.testing.assert_allclose(
            clean_fit["parameters"], zero_noise_fit["parameters"], atol=1e-10
        )

    def test_noise_is_reproducible_and_scales_with_sigma(self) -> None:
        first = add_gaussian_image_noise(self.clean_pixels, 1.0, seed=NOISE_RANDOM_SEED)
        repeated = add_gaussian_image_noise(
            self.clean_pixels, 1.0, seed=NOISE_RANDOM_SEED
        )
        different_sigma = add_gaussian_image_noise(
            self.clean_pixels, 2.0, seed=NOISE_RANDOM_SEED
        )
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.array_equal(first, different_sigma))

    def test_noise_does_not_mutate_scene_or_ground_truth_transform(self) -> None:
        original_points = self.scene["points"].copy()
        original_pixels = self.scene["pixels"].copy()
        original_transform = NOMINAL_TRANSFORM.copy()
        add_gaussian_image_noise(self.scene["pixels"], 1.5, seed=11)
        np.testing.assert_array_equal(self.scene["points"], original_points)
        np.testing.assert_array_equal(self.scene["pixels"], original_pixels)
        np.testing.assert_array_equal(NOMINAL_TRANSFORM, original_transform)
        np.testing.assert_array_equal(
            lidar_to_camera_transform(np.zeros(6)), original_transform
        )

    def test_rotation_error_uses_relative_rotation_matrix(self) -> None:
        ground_truth = np.array([0.3, -0.2, 0.1, 0.0, 0.0, 0.0])
        estimated = np.array([-0.15, 0.4, 0.22, 0.0, 0.0, 0.0])
        expected_relative = (
            lidar_to_camera_transform(estimated)[:3, :3]
            @ lidar_to_camera_transform(ground_truth)[:3, :3].T
        )
        expected_error = np.degrees(
            Rotation.from_matrix(expected_relative).magnitude()
        )
        result = pose_recovery_errors(estimated, ground_truth)
        self.assertAlmostEqual(result["rotation_error_deg"], expected_error)

    def test_translation_error_is_euclidean_transform_difference(self) -> None:
        ground_truth = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
        estimated = np.array([-0.2, 0.3, 0.15, 0.7, -0.1, 0.2])
        expected = np.linalg.norm(
            lidar_to_camera_transform(estimated)[:3, 3]
            - lidar_to_camera_transform(ground_truth)[:3, 3]
        )
        result = pose_recovery_errors(estimated, ground_truth)
        self.assertAlmostEqual(result["translation_error_m"], expected)

    def test_experiment_runs_all_five_levels_and_recovers_clean_pose(self) -> None:
        results = run_noise_robustness_experiment(
            self.points, self.clean_pixels, seed=NOISE_RANDOM_SEED
        )
        self.assertEqual(
            [row["noise_sigma_px"] for row in results], list(NOISE_LEVELS_PX)
        )
        self.assertTrue(all(isinstance(row["success"], bool) for row in results))
        self.assertTrue(all("parameters" in row for row in results))
        self.assertTrue(results[0]["success"])
        self.assertLess(results[0]["final_rmse_px"], 1e-3)

    def test_failed_optimization_is_recorded_and_other_levels_continue(self) -> None:
        with patch(
            "noise_experiment.calibrate_extrinsics",
            side_effect=RuntimeError("simulated optimizer failure"),
        ):
            results = run_noise_robustness_experiment(
                self.points, self.clean_pixels, seed=NOISE_RANDOM_SEED
            )
        self.assertEqual(len(results), len(NOISE_LEVELS_PX))
        self.assertTrue(all(row["success"] is False for row in results))
        self.assertTrue(
            all("simulated optimizer failure" in row["message"] for row in results)
        )
        self.assertTrue(all(np.isnan(row["final_rmse_px"]) for row in results))


if __name__ == "__main__":
    unittest.main()
