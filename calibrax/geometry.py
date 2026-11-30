"""Coordinate transforms and pinhole projection for the CalibraX simulator."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
FX = 800.0
FY = 800.0
CX = IMAGE_WIDTH / 2.0
CY = IMAGE_HEIGHT / 2.0

CAMERA_MATRIX = np.array(
    [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]], dtype=float
)

# LiDAR X-forward/Y-left/Z-up to camera X-right/Y-down/Z-forward.
NOMINAL_ROTATION = np.array(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=float
)
NOMINAL_TRANSFORM = np.eye(4, dtype=float)
NOMINAL_TRANSFORM[:3, :3] = NOMINAL_ROTATION


def _points_array(points: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain only finite values")
    return points


def perturbation_transform(parameters: np.ndarray) -> np.ndarray:
    """Build a camera-frame perturbation from [roll, pitch, yaw, x, y, z].

    Angles are radians; translation is metres. SciPy's lowercase ``xyz`` Euler
    convention is used, followed by translation in camera coordinates.
    """
    parameters = np.asarray(parameters, dtype=float)
    if parameters.shape != (6,) or not np.all(np.isfinite(parameters)):
        raise ValueError("parameters must be six finite values")
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = Rotation.from_euler("xyz", parameters[:3]).as_matrix()
    transform[:3, 3] = parameters[3:]
    return transform


def lidar_to_camera_transform(parameters: np.ndarray | None = None) -> np.ndarray:
    """Return ``T_camera_lidar = T_perturbation @ T_nominal``.

    A zero perturbation therefore yields exactly the nominal frame conversion.
    """
    if parameters is None:
        return NOMINAL_TRANSFORM.copy()
    return perturbation_transform(parameters) @ NOMINAL_TRANSFORM


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Transform row-major 3D points by a 4x4 homogeneous matrix."""
    points = _points_array(points, "points")
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("transform must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("transform must have homogeneous bottom row [0, 0, 0, 1]")
    return points @ transform[:3, :3].T + transform[:3, 3]


def project_camera_points(
    camera_points: np.ndarray,
    *,
    clip_to_image: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points to pixels and return their validity mask.

    Validity always requires finite points in front of the camera. When
    ``clip_to_image`` is true, the returned mask also applies the image frustum.
    Invalid pixels are NaN, allowing callers to safely plot or filter them.
    """
    points = _points_array(camera_points, "camera_points")
    depth = points[:, 2]
    valid = depth > 1e-6
    pixels = np.full((len(points), 2), np.nan, dtype=float)
    pixels[valid, 0] = FX * points[valid, 0] / depth[valid] + CX
    pixels[valid, 1] = FY * points[valid, 1] / depth[valid] + CY
    valid &= np.all(np.isfinite(pixels), axis=1)
    if clip_to_image:
        valid &= (
            (pixels[:, 0] >= 0.0)
            & (pixels[:, 0] < IMAGE_WIDTH)
            & (pixels[:, 1] >= 0.0)
            & (pixels[:, 1] < IMAGE_HEIGHT)
        )
    pixels[~valid] = np.nan
    return pixels, valid


def project_lidar_points(
    points: np.ndarray,
    parameters: np.ndarray | None = None,
    *,
    clip_to_image: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform LiDAR points and return camera points, pixels, and validity."""
    camera_points = transform_points(points, lidar_to_camera_transform(parameters))
    pixels, valid = project_camera_points(camera_points, clip_to_image=clip_to_image)
    return camera_points, pixels, valid


def rotation_error_degrees(parameters: np.ndarray) -> float:
    """Magnitude of the rotation perturbation, in degrees."""
    parameters = np.asarray(parameters, dtype=float)
    if parameters.shape != (6,):
        raise ValueError("parameters must have shape (6,)")
    return float(np.degrees(np.linalg.norm(parameters[:3])))


def self_test() -> None:
    """Run focused numerical checks for the coordinate convention."""
    identity = lidar_to_camera_transform(np.zeros(6))
    assert np.array_equal(identity, NOMINAL_TRANSFORM)
    sample = np.array([[3.0, 2.0, 1.0]])
    camera = transform_points(sample, identity)
    assert np.allclose(camera, [[-2.0, -1.0, 3.0]])
    pixels, valid = project_camera_points(np.array([[0.0, 0.0, 2.0]]))
    assert valid.tolist() == [True]
    assert np.allclose(pixels, [[CX, CY]])
    invalid_pixels, invalid = project_camera_points(
        np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    )
    assert not np.any(invalid)
    assert np.all(np.isnan(invalid_pixels))


if __name__ == "__main__":
    self_test()
    print("geometry self-tests passed")
