"""Bounded deterministic optimization of LiDAR-to-camera perturbations."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from geometry import lidar_to_camera_transform, project_camera_points, transform_points

ANGLE_LIMIT = np.deg2rad(20.0)
TRANSLATION_LIMIT = 4.0
PARAMETER_BOUNDS = [(-ANGLE_LIMIT, ANGLE_LIMIT)] * 3 + [
    (-TRANSLATION_LIMIT, TRANSLATION_LIMIT)
] * 3


def _project_unclipped(
    lidar_points: np.ndarray, parameters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    camera_points = transform_points(
        lidar_points, lidar_to_camera_transform(parameters)
    )
    return project_camera_points(camera_points, clip_to_image=False)


def reprojection_rmse(
    lidar_points: np.ndarray, target_pixels: np.ndarray, parameters: np.ndarray
) -> float:
    """Compute pixel RMSE over correspondences with positive camera depth."""
    target_pixels = np.asarray(target_pixels, dtype=float)
    pixels, valid = _project_unclipped(lidar_points, parameters)
    if target_pixels.shape != pixels.shape or not np.all(np.isfinite(target_pixels)):
        raise ValueError("target_pixels must be finite and match shape (N, 2)")
    if not np.all(valid):
        return float("inf")
    return float(np.sqrt(np.mean(np.sum((pixels - target_pixels) ** 2, axis=1))))


def calibrate_extrinsics(
    lidar_points: np.ndarray,
    target_pixels: np.ndarray,
    initial_parameters: np.ndarray,
) -> dict[str, object]:
    """Optimize all six perturbation parameters against known pixel matches.

    The objective is mean squared 2D pixel residual plus a depth barrier for
    points behind or too close to the camera. Parameter bounds constrain the
    search. The fitted transform is the perturbation composed with the fixed
    nominal axis conversion, not an unconstrained replacement for that conversion.
    """
    lidar_points = np.asarray(lidar_points, dtype=float)
    target_pixels = np.asarray(target_pixels, dtype=float)
    initial_parameters = np.asarray(initial_parameters, dtype=float)
    if lidar_points.ndim != 2 or lidar_points.shape[1] != 3:
        raise ValueError("lidar_points must have shape (N, 3)")
    if target_pixels.shape != (len(lidar_points), 2) or len(lidar_points) < 6:
        raise ValueError("target_pixels must have shape (N, 2), with at least 6 points")
    if initial_parameters.shape != (6,) or not np.all(np.isfinite(initial_parameters)):
        raise ValueError("initial_parameters must contain six finite values")
    if not np.all(np.isfinite(lidar_points)) or not np.all(np.isfinite(target_pixels)):
        raise ValueError("correspondences must be finite")

    initial_parameters = np.clip(
        initial_parameters,
        [bound[0] for bound in PARAMETER_BOUNDS],
        [bound[1] for bound in PARAMETER_BOUNDS],
    )
    initial_rmse = reprojection_rmse(lidar_points, target_pixels, initial_parameters)

    def objective(parameters: np.ndarray) -> float:
        camera_points = transform_points(
            lidar_points, lidar_to_camera_transform(parameters)
        )
        depth = camera_points[:, 2]
        safe_camera_points = camera_points.copy()
        safe_camera_points[:, 2] = np.maximum(depth, 0.05)
        pixels, _ = project_camera_points(
            safe_camera_points, clip_to_image=False
        )
        residual = pixels - target_pixels
        pixel_loss = np.mean(np.sum(residual * residual, axis=1))
        depth_violation = np.minimum(depth - 0.05, 0.0)
        depth_penalty = 1e6 * np.sum(depth_violation * depth_violation)
        return float(pixel_loss + depth_penalty)

    result = minimize(
        objective,
        initial_parameters,
        method="L-BFGS-B",
        bounds=PARAMETER_BOUNDS,
        options={"maxiter": 1200, "ftol": 1e-13, "gtol": 1e-9, "maxls": 40},
    )
    final_parameters = np.asarray(result.x, dtype=float)
    final_rmse = reprojection_rmse(lidar_points, target_pixels, final_parameters)
    return {
        "parameters": final_parameters,
        "initial_parameters": initial_parameters,
        "initial_rmse": initial_rmse,
        "final_rmse": final_rmse,
        "success": bool(result.success and np.isfinite(final_rmse)),
        "message": str(result.message),
        "iterations": int(result.nit),
        "evaluations": int(result.nfev),
    }


if __name__ == "__main__":
    from data_gen import generate_scene

    scene = generate_scene()
    perturbed = np.deg2rad([2.0, -1.5, 2.5, 0.0, 0.0, 0.0])
    perturbed[3:] = [0.25, -0.18, 0.3]
    fit = calibrate_extrinsics(
        scene["lidar_correspondences"], scene["pixels"], perturbed
    )
    print(
        f"RMSE: {fit['initial_rmse']:.3f} -> {fit['final_rmse']:.6f} px "
        f"({fit['message']})"
    )
