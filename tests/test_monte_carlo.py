"""Tests for Monte Carlo noise evaluation and Streamlit configuration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibrax"))

from data_gen import generate_scene
from geometry import NOMINAL_TRANSFORM
from noise_experiment import (
    EXPERIMENT_INITIAL_PARAMETERS,
    MONTE_CARLO_MASTER_SEED_DEFAULT,
    MONTE_CARLO_TRIALS_DEFAULT,
    NOISE_LEVELS_PX,
    run_monte_carlo_experiment,
    summarize_monte_carlo_results,
)


def successful_fit(_points: np.ndarray, _pixels: np.ndarray, _initial: np.ndarray):
    return {"parameters": np.zeros(6), "success": True, "message": "mock fit"}


class MonteCarloTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        scene = generate_scene()
        indices = np.linspace(0, len(scene["pixels"]) - 1, 24, dtype=int)
        cls.points = scene["lidar_correspondences"][indices]
        cls.clean_pixels = scene["pixels"][indices]

    def test_default_configuration_is_five_levels_and_thirty_trials(self) -> None:
        self.assertEqual(NOISE_LEVELS_PX, (0.0, 0.5, 1.0, 1.5, 2.0))
        self.assertEqual(MONTE_CARLO_TRIALS_DEFAULT, 30)
        self.assertEqual(MONTE_CARLO_MASTER_SEED_DEFAULT, 2026)

    def test_default_run_calls_optimizer_150_times_with_same_initial_pose(self) -> None:
        calls: list[tuple[np.ndarray, np.ndarray]] = []

        def capture_fit(points, pixels, initial):
            calls.append((pixels.copy(), initial.copy()))
            return successful_fit(points, pixels, initial)

        progress: list[tuple[int, int]] = []
        with patch("noise_experiment.calibrate_extrinsics", side_effect=capture_fit):
            result = run_monte_carlo_experiment(
                self.points,
                self.clean_pixels,
                progress_callback=lambda completed, total: progress.append(
                    (completed, total)
                ),
            )
        self.assertEqual(len(calls), 5 * MONTE_CARLO_TRIALS_DEFAULT)
        self.assertEqual(len(result["trials"]), 150)
        self.assertEqual(len(result["summary"]), 5)
        self.assertTrue(
            all(
                np.array_equal(initial, EXPERIMENT_INITIAL_PARAMETERS)
                for _, initial in calls
            )
        )
        self.assertEqual(
            progress,
            [(number, 150) for number in range(1, 151)],
        )

    def test_trial_noise_is_independent_and_reproducible(self) -> None:
        def capture_run(master_seed: int):
            observations: list[np.ndarray] = []

            def capture_fit(points, pixels, initial):
                observations.append(pixels.copy())
                return successful_fit(points, pixels, initial)

            with patch(
                "noise_experiment.calibrate_extrinsics", side_effect=capture_fit
            ):
                result = run_monte_carlo_experiment(
                    self.points,
                    self.clean_pixels,
                    num_trials=3,
                    master_seed=master_seed,
                )
            return result, observations

        first_result, first_observations = capture_run(2026)
        repeated_result, repeated_observations = capture_run(2026)
        different_seed_result, different_seed_observations = capture_run(2027)

        np.testing.assert_array_equal(first_observations, repeated_observations)
        self.assertEqual(
            [row["noise_seed"] for row in first_result["trials"]],
            [row["noise_seed"] for row in repeated_result["trials"]],
        )
        self.assertEqual(
            len({row["noise_seed"] for row in first_result["trials"]}),
            len(first_result["trials"]),
        )
        # Noise level 1.0 is the third block; its independent trials differ.
        level_start = 2 * 3
        self.assertFalse(
            np.array_equal(
                first_observations[level_start],
                first_observations[level_start + 1],
            )
        )
        self.assertFalse(
            np.array_equal(
                first_observations[level_start],
                different_seed_observations[level_start],
            )
        )
        for first, repeated in zip(
            first_result["trials"], repeated_result["trials"]
        ):
            for key in (
                "noise_sigma_px",
                "noise_seed",
                "final_rmse_px",
                "rotation_error_deg",
                "translation_error_m",
                "success",
            ):
                self.assertEqual(first[key], repeated[key])
            np.testing.assert_array_equal(first["parameters"], repeated["parameters"])
        self.assertNotEqual(
            first_result["trials"][level_start]["noise_seed"],
            different_seed_result["trials"][level_start]["noise_seed"],
        )

    def test_scene_and_ground_truth_transform_are_unchanged(self) -> None:
        points_before = self.points.copy()
        pixels_before = self.clean_pixels.copy()
        transform_before = NOMINAL_TRANSFORM.copy()
        with patch("noise_experiment.calibrate_extrinsics", side_effect=successful_fit):
            run_monte_carlo_experiment(
                self.points, self.clean_pixels, num_trials=1, master_seed=8
            )
        np.testing.assert_array_equal(self.points, points_before)
        np.testing.assert_array_equal(self.clean_pixels, pixels_before)
        np.testing.assert_array_equal(NOMINAL_TRANSFORM, transform_before)

    def test_streamlit_navigation_loads_both_pages(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "calibrax" / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=90).run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertTrue(
            any("LiDAR ↔ Camera Extrinsic Calibration" in item.value for item in app.markdown)
        )

        app.switch_page("pages/1_Learn_the_Basics.py").run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertTrue(
            any("From a laser pulse to a pixel" in item.value for item in app.markdown)
        )

        app.switch_page("app.py").run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertTrue(
            any("LiDAR ↔ Camera Extrinsic Calibration" in item.value for item in app.markdown)
        )

    def test_statistics_use_sample_std_and_exclude_failed_runs(self) -> None:
        rows = [
            {
                "noise_sigma_px": 0.0,
                "success": True,
                "final_rmse_px": 1.0,
                "rotation_error_deg": 2.0,
                "translation_error_m": 0.1,
                "execution_time_s": 0.2,
            },
            {
                "noise_sigma_px": 0.0,
                "success": True,
                "final_rmse_px": 3.0,
                "rotation_error_deg": 4.0,
                "translation_error_m": 0.3,
                "execution_time_s": 0.4,
            },
            {
                "noise_sigma_px": 0.0,
                "success": False,
                "final_rmse_px": 999.0,
                "rotation_error_deg": 999.0,
                "translation_error_m": 999.0,
                "execution_time_s": 10.0,
            },
        ]
        summary = summarize_monte_carlo_results(rows)[0]
        self.assertEqual(summary["successful_runs"], 2)
        self.assertEqual(summary["failed_runs"], 1)
        self.assertAlmostEqual(summary["success_rate"], 2 / 3)
        self.assertAlmostEqual(summary["mean_rmse_px"], 2.0)
        self.assertAlmostEqual(summary["std_rmse_px"], np.sqrt(2.0))
        self.assertAlmostEqual(summary["mean_rotation_error_deg"], 3.0)
        self.assertAlmostEqual(
            summary["std_rotation_error_deg"], np.sqrt(2.0)
        )
        self.assertAlmostEqual(summary["mean_translation_error_m"], 0.2)
        self.assertAlmostEqual(
            summary["std_translation_error_m"], np.sqrt(0.02)
        )
        self.assertAlmostEqual(summary["mean_execution_time_s"], (0.2 + 0.4 + 10) / 3)

    def test_one_success_has_undefined_std_and_zero_success_is_safe(self) -> None:
        rows = [
            {
                "noise_sigma_px": 0.5,
                "success": True,
                "final_rmse_px": 1.5,
                "rotation_error_deg": 0.2,
                "translation_error_m": 0.03,
                "execution_time_s": 0.1,
            },
            {
                "noise_sigma_px": 1.0,
                "success": False,
                "final_rmse_px": float("nan"),
                "rotation_error_deg": float("nan"),
                "translation_error_m": float("nan"),
                "execution_time_s": 0.2,
            },
        ]
        summaries = summarize_monte_carlo_results(rows)
        one_success = summaries[1]
        self.assertEqual(one_success["successful_runs"], 1)
        self.assertEqual(one_success["mean_rmse_px"], 1.5)
        self.assertTrue(np.isnan(one_success["std_rmse_px"]))
        no_success = summaries[2]
        self.assertEqual(no_success["successful_runs"], 0)
        self.assertEqual(no_success["success_rate"], 0.0)
        self.assertTrue(np.isnan(no_success["mean_rmse_px"]))
        self.assertTrue(np.isnan(no_success["std_rmse_px"]))
        self.assertTrue(np.isnan(no_success["mean_rotation_error_deg"]))
        self.assertTrue(np.isnan(no_success["mean_translation_error_m"]))

    def test_optimizer_failures_are_reported_and_excluded(self) -> None:
        with patch(
            "noise_experiment.calibrate_extrinsics",
            return_value={
                "parameters": np.zeros(6),
                "success": False,
                "message": "iteration limit",
            },
        ):
            result = run_monte_carlo_experiment(
                self.points, self.clean_pixels, num_trials=1, master_seed=17
            )
        self.assertTrue(all(not row["success"] for row in result["trials"]))
        self.assertTrue(
            all(row["successful_runs"] == 0 for row in result["summary"])
        )
        self.assertTrue(
            all(np.isnan(row["mean_rmse_px"]) for row in result["summary"])
        )

    def test_streamlit_monte_carlo_defaults_and_existing_single_run_remain(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "calibrax" / "simulator.py"
        app = AppTest.from_file(str(app_path), default_timeout=90).run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(
            next(
                widget.value
                for widget in app.number_input
                if widget.label == "Trials per noise level"
            ),
            30,
        )
        self.assertEqual(
            next(
                widget.value
                for widget in app.number_input
                if widget.label == "Master random seed"
            ),
            2026,
        )
        self.assertEqual(
            next(
                widget.value
                for widget in app.selectbox
                if widget.label == "Gaussian noise σ"
            ),
            0.0,
        )
        self.assertNotIn("monte_carlo_experiment_result", app.session_state)
        self.assertEqual(len(app.get("plotly_chart")), 3)
        self.assertTrue(
            any(button.label == "Run noise experiment" for button in app.button)
        )
        self.assertTrue(
            any(
                button.label == "Run Monte Carlo Experiment"
                for button in app.button
            )
        )

    def test_streamlit_handles_all_failed_monte_carlo_runs(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "calibrax" / "simulator.py"
        with patch(
            "noise_experiment.calibrate_extrinsics",
            return_value={
                "parameters": np.zeros(6),
                "success": False,
                "message": "simulated non-convergence",
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=90).run()
            next(
                widget
                for widget in app.number_input
                if widget.label == "Trials per noise level"
            ).set_value(1)
            app.run()
            next(
                button
                for button in app.button
                if button.label == "Run Monte Carlo Experiment"
            ).click()
            app.run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        result = app.session_state["monte_carlo_experiment_result"]
        self.assertTrue(
            all(row["successful_runs"] == 0 for row in result["summary"])
        )
        self.assertTrue(
            all(np.isnan(row["mean_rmse_px"]) for row in result["summary"])
        )
        self.assertEqual(len(app.get("plotly_chart")), 6)
        self.assertTrue(any("Some optimizations failed" in item.value for item in app.warning))


if __name__ == "__main__":
    unittest.main()
