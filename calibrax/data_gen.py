"""Deterministic synthetic LiDAR scene and camera correspondences."""

from __future__ import annotations

import numpy as np

from geometry import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NOMINAL_TRANSFORM,
    project_camera_points,
    transform_points,
)


def _cuboid_points(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    samples_per_edge: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cuboid corners and deterministic samples on its six faces."""
    center_array = np.asarray(center, dtype=float)
    half = np.asarray(size, dtype=float) / 2.0
    corners = np.array(
        [
            center_array + half * np.array([sx, sy, sz])
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
    )
    axis = np.linspace(-1.0, 1.0, samples_per_edge)
    surface = []
    for fixed_axis in range(3):
        free_axes = [index for index in range(3) if index != fixed_axis]
        for side in (-1.0, 1.0):
            for first in axis:
                for second in axis:
                    offset = np.zeros(3)
                    offset[fixed_axis] = side * half[fixed_axis]
                    offset[free_axes[0]] = first * half[free_axes[0]]
                    offset[free_axes[1]] = second * half[free_axes[1]]
                    surface.append(center_array + offset)
    return corners, np.asarray(surface)


def generate_scene(seed: int = 17) -> dict[str, np.ndarray]:
    """Generate a ground plane, three obstacles, and valid ideal correspondences.

    Returns raw scene points (including points outside the camera image), cuboid
    corners, and image-visible ground-truth point/pixel correspondences.
    """
    rng = np.random.default_rng(seed)

    # A sampled ground plane provides broad lateral and range coverage.
    ground_x = np.arange(5.0, 61.0, 2.0)
    ground_y = np.arange(-18.0, 18.1, 1.0)
    gx, gy = np.meshgrid(ground_x, ground_y, indexing="ij")
    ground = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))

    obstacle_specs = (
        ((10.0, 0.0, 1.25), (2.4, 2.0, 2.5)),
        ((25.0, 2.5, 1.8), (3.0, 2.4, 3.6)),
        ((50.0, -3.0, 2.2), (4.0, 3.0, 4.4)),
    )
    corners_by_obstacle = []
    surfaces = []
    for center, size in obstacle_specs:
        corners, surface = _cuboid_points(center, size)
        corners_by_obstacle.append(corners)
        surfaces.append(surface)
    corners = np.concatenate(corners_by_obstacle)
    obstacle_surface = np.concatenate(surfaces)

    # Small, repeatable measurement-like spread avoids a perfectly regular-only
    # point pattern while preserving exact synthetic correspondences.
    jitter = rng.normal(0.0, 0.012, size=obstacle_surface.shape)
    obstacle_points = obstacle_surface + jitter
    all_points = np.vstack((ground, obstacle_points, corners))

    camera_points = transform_points(all_points, NOMINAL_TRANSFORM)
    pixels, in_image = project_camera_points(camera_points, clip_to_image=True)
    visible_points = all_points[in_image]
    visible_camera_points = camera_points[in_image]
    visible_pixels = pixels[in_image]

    return {
        "points": all_points,
        "ground_points": ground,
        "obstacle_points": obstacle_points,
        "cuboid_corners": corners,
        "camera_points": visible_camera_points,
        "lidar_correspondences": visible_points,
        "pixels": visible_pixels,
        "image_size": np.array([IMAGE_WIDTH, IMAGE_HEIGHT], dtype=int),
    }


if __name__ == "__main__":
    scene = generate_scene()
    print(
        f"Generated {len(scene['points'])} LiDAR points; "
        f"{len(scene['pixels'])} ground-truth image correspondences."
    )
