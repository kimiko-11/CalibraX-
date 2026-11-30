"""Reproducible image-measurement noise and calibration robustness experiment."""

from __future__ import annotations

from time import perf_counter
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import lidar_to_camera_transform
from optimizer import calibrate_extrinsics, reprojection_rmse

NOISE_LEVELS_PX = (0.0, 0.5, 1.0, 1.5, 2.0)
NOISE_RANDOM_SEED = 2026
MONTE_CARLO_TRIALS_DEFAULT = 30
MONTE_CARLO_MASTER_SEED_DEFAULT = 2026
EXPERIMENT_INITIAL_PARAMETERS = np.array(
    [*np.deg2rad([2.0, -1.5, 2.5]), 0.25, -0.18, 0.3], dtype=float
)
GROUND_TRUTH_PARAMETERS = np.zeros(6, dtype=float)


def add_gaussian_image_noise(
    clean_pixels: np.ndarray,
    sigma_px: float,
    seed: int = NOISE_RANDOM_SEED,
) -> np.ndarray:
    """Return a separate observation array with independent pixel noise."""
    clean_pixels = np.asarray(clean_pixels, dtype=float)
    if clean_pixels.ndim != 2 or clean_pixels.shape[1] != 2:
        raise ValueError("clean_pixels must have shape (N, 2)")
    if not np.all(np.isfinite(clean_pixels)):
        raise ValueError("clean_pixels must contain only finite values")
    if not np.isfinite(sigma_px) or sigma_px < 0:
        raise ValueError("sigma_px must be finite and nonnegative")
    if sigma_px == 0:
        return clean_pixels.copy()
    rng = np.random.default_rng(seed)
    return clean_pixels + rng.normal(0.0, sigma_px, size=clean_pixels.shape)


def pose_recovery_errors(
    estimated_parameters: np.ndarray,
    ground_truth_parameters: np.ndarray = GROUND_TRUTH_PARAMETERS,
) -> dict[str, float]:
    """Measure relative rotation angle and translation-vector error."""
    estimated_parameters = np.asarray(estimated_parameters, dtype=float)
    ground_truth_parameters = np.asarray(ground_truth_parameters, dtype=float)
    if estimated_parameters.shape != (6,) or not np.all(
        np.isfinite(estimated_parameters)
    ):
        raise ValueError("estimated_parameters must contain six finite values")
    if ground_truth_parameters.shape != (6,) or not np.all(
        np.isfinite(ground_truth_parameters)
    ):
        raise ValueError("ground_truth_parameters must contain six finite values")

    estimated_transform = lidar_to_camera_transform(estimated_parameters)
    ground_truth_transform = lidar_to_camera_transform(ground_truth_parameters)
    relative_rotation = (
        estimated_transform[:3, :3] @ ground_truth_transform[:3, :3].T
    )
    rotation_error_deg = float(
        np.degrees(Rotation.from_matrix(relative_rotation).magnitude())
    )
    translation_error_m = float(
        np.linalg.norm(
            estimated_transform[:3, 3] - ground_truth_transform[:3, 3]
        )
    )
    return {
        "rotation_error_deg": rotation_error_deg,
        "translation_error_m": translation_error_m,
    }


def run_noise_robustness_experiment(
    lidar_points: np.ndarray,
    clean_pixels: np.ndarray,
    *,
    seed: int = NOISE_RANDOM_SEED,
    initial_parameters: np.ndarray = EXPERIMENT_INITIAL_PARAMETERS,
) -> list[dict[str, object]]:
    """Fit the same six-DoF initialization against five reproducible noise levels."""
    lidar_points = np.asarray(lidar_points, dtype=float)
    clean_pixels = np.asarray(clean_pixels, dtype=float)
    initial_parameters = np.asarray(initial_parameters, dtype=float)
    if lidar_points.ndim != 2 or lidar_points.shape[1] != 3:
        raise ValueError("lidar_points must have shape (N, 3)")
    if clean_pixels.shape != (len(lidar_points), 2) or len(lidar_points) < 6:
        raise ValueError("clean_pixels must have shape (N, 2), with at least 6 points")
    if not np.all(np.isfinite(lidar_points)) or not np.all(
        np.isfinite(clean_pixels)
    ):
        raise ValueError("experiment correspondences must be finite")
    if initial_parameters.shape != (6,) or not np.all(
        np.isfinite(initial_parameters)
    ):
        raise ValueError("initial_parameters must contain six finite values")

    results: list[dict[str, object]] = []
    for sigma_px in NOISE_LEVELS_PX:
        started = perf_counter()
        try:
            observations = add_gaussian_image_noise(clean_pixels, sigma_px, seed)
            fit = calibrate_extrinsics(
                lidar_points, observations, initial_parameters.copy()
            )
            elapsed = perf_counter() - started
            recovered_parameters = np.asarray(fit["parameters"], dtype=float)
            final_rmse = reprojection_rmse(
                lidar_points, observations, recovered_parameters
            )
            errors = pose_recovery_errors(recovered_parameters)
            success = bool(bool(fit["success"]) and np.isfinite(final_rmse))
            results.append(
                {
                    "noise_sigma_px": float(sigma_px),
                    "final_rmse_px": float(final_rmse),
                    **errors,
                    "parameters": recovered_parameters.copy(),
                    "success": success,
                    "execution_time_s": float(elapsed),
                    "message": str(fit.get("message", "")),
                }
            )
        except Exception as error:
            results.append(
                {
                    "noise_sigma_px": float(sigma_px),
                    "final_rmse_px": float("nan"),
                    "rotation_error_deg": float("nan"),
                    "translation_error_m": float("nan"),
                    "parameters": np.full(6, np.nan),
                    "success": False,
                    "execution_time_s": float(perf_counter() - started),
                    "message": f"{type(error).__name__}: {error}",
                }
            )
    return results


def _mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if len(finite_values) == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(finite_values))
    sample_std = (
        float(np.std(finite_values, ddof=1))
        if len(finite_values) >= 2
        else float("nan")
    )
    return mean, sample_std


def summarize_monte_carlo_results(
    trial_results: list[dict[str, object]],
) -> list[dict[str, float | int]]:
    """Summarize each noise level, excluding unsuccessful runs from accuracy stats."""
    summaries: list[dict[str, float | int]] = []
    metric_fields = (
        ("final_rmse_px", "mean_rmse_px", "std_rmse_px"),
        ("rotation_error_deg", "mean_rotation_error_deg", "std_rotation_error_deg"),
        (
            "translation_error_m",
            "mean_translation_error_m",
            "std_translation_error_m",
        ),
    )
    for sigma_px in NOISE_LEVELS_PX:
        rows = [
            row
            for row in trial_results
            if float(row["noise_sigma_px"]) == sigma_px
        ]
        successful_rows = [
            row
            for row in rows
            if bool(row.get("success", False))
            and all(
                np.isfinite(float(row[field]))
                for field, _, _ in metric_fields
            )
        ]
        summary: dict[str, float | int] = {
            "noise_sigma_px": float(sigma_px),
            "trials": len(rows),
            "successful_runs": len(successful_rows),
            "failed_runs": len(rows) - len(successful_rows),
            "success_rate": (
                len(successful_rows) / len(rows) if rows else 0.0
            ),
        }
        for field, mean_name, std_name in metric_fields:
            mean, sample_std = _mean_and_sample_std(
                [float(row[field]) for row in successful_rows]
            )
            summary[mean_name] = mean
            summary[std_name] = sample_std
        mean_time, _ = _mean_and_sample_std(
            [
                float(row["execution_time_s"])
                for row in rows
                if np.isfinite(float(row["execution_time_s"]))
            ]
        )
        summary["mean_execution_time_s"] = mean_time
        summaries.append(summary)
    return summaries


def run_monte_carlo_experiment(
    lidar_points: np.ndarray,
    clean_pixels: np.ndarray,
    *,
    num_trials: int = MONTE_CARLO_TRIALS_DEFAULT,
    master_seed: int = MONTE_CARLO_MASTER_SEED_DEFAULT,
    initial_parameters: np.ndarray = EXPERIMENT_INITIAL_PARAMETERS,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Run independent seeded calibration trials at each configured noise level."""
    lidar_points = np.asarray(lidar_points, dtype=float)
    clean_pixels = np.asarray(clean_pixels, dtype=float)
    initial_parameters = np.asarray(initial_parameters, dtype=float)
    if lidar_points.ndim != 2 or lidar_points.shape[1] != 3:
        raise ValueError("lidar_points must have shape (N, 3)")
    if clean_pixels.shape != (len(lidar_points), 2) or len(lidar_points) < 6:
        raise ValueError("clean_pixels must have shape (N, 2), with at least 6 points")
    if not np.all(np.isfinite(lidar_points)) or not np.all(
        np.isfinite(clean_pixels)
    ):
        raise ValueError("experiment correspondences must be finite")
    if initial_parameters.shape != (6,) or not np.all(
        np.isfinite(initial_parameters)
    ):
        raise ValueError("initial_parameters must contain six finite values")
    if (
        isinstance(num_trials, bool)
        or not isinstance(num_trials, (int, np.integer))
        or num_trials < 1
    ):
        raise ValueError("num_trials must be a positive integer")
    if (
        isinstance(master_seed, bool)
        or not isinstance(master_seed, (int, np.integer))
        or master_seed < 0
    ):
        raise ValueError("master_seed must be a nonnegative integer")

    num_trials = int(num_trials)
    master_seed = int(master_seed)
    total_runs = len(NOISE_LEVELS_PX) * num_trials
    child_seeds = np.random.SeedSequence(master_seed).spawn(total_runs)
    initial_parameters = initial_parameters.copy()
    trial_results: list[dict[str, object]] = []
    completed_runs = 0

    for level_index, sigma_px in enumerate(NOISE_LEVELS_PX):
        for trial_index in range(num_trials):
            seed_index = level_index * num_trials + trial_index
            trial_seed = int(
                child_seeds[seed_index].generate_state(1, dtype=np.uint32)[0]
            )
            started = perf_counter()
            try:
                observations = add_gaussian_image_noise(
                    clean_pixels, sigma_px, seed=trial_seed
                )
                fit = calibrate_extrinsics(
                    lidar_points, observations, initial_parameters.copy()
                )
                recovered_parameters = np.asarray(fit["parameters"], dtype=float)
                final_rmse = reprojection_rmse(
                    lidar_points, observations, recovered_parameters
                )
                errors = pose_recovery_errors(recovered_parameters)
                elapsed = float(perf_counter() - started)
                accuracy_values = (
                    final_rmse,
                    errors["rotation_error_deg"],
                    errors["translation_error_m"],
                )
                success = bool(
                    bool(fit["success"])
                    and all(np.isfinite(value) for value in accuracy_values)
                )
                trial_results.append(
                    {
                        "noise_sigma_px": float(sigma_px),
                        "trial": trial_index + 1,
                        "noise_seed": trial_seed,
                        "final_rmse_px": float(final_rmse),
                        **errors,
                        "parameters": recovered_parameters.copy(),
                        "success": success,
                        "execution_time_s": elapsed,
                        "message": str(fit.get("message", "")),
                    }
                )
            except Exception as error:
                trial_results.append(
                    {
                        "noise_sigma_px": float(sigma_px),
                        "trial": trial_index + 1,
                        "noise_seed": trial_seed,
                        "final_rmse_px": float("nan"),
                        "rotation_error_deg": float("nan"),
                        "translation_error_m": float("nan"),
                        "parameters": np.full(6, np.nan),
                        "success": False,
                        "execution_time_s": float(perf_counter() - started),
                        "message": f"{type(error).__name__}: {error}",
                    }
                )
            completed_runs += 1
            if progress_callback is not None:
                progress_callback(completed_runs, total_runs)

    return {
        "master_seed": master_seed,
        "num_trials_per_level": num_trials,
        "noise_levels_px": list(NOISE_LEVELS_PX),
        "initial_parameters": initial_parameters,
        "trials": trial_results,
        "summary": summarize_monte_carlo_results(trial_results),
    }
