"""Plane coordinates, structured sampling and velocity-plane fields."""
from __future__ import annotations

import numpy as np

from reference_repos.eddyson.src.eddyson.flow import fields as physics
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read


named_plane_axes = {
    "frontal": (1, 2, "y [m]", "z [m]", "Frontal"),
    "horizontal": (0, 1, "x [m]", "y [m]", "Horizontal"),
    "vertical": (0, 2, "x [m]", "z [m]", "Vertical"),
}


def get_plane_points(plane):
    return read.to_numpy_array(plane.points)


def require_nonempty_plane(plane, plane_name: str) -> None:
    if plane.n_points == 0:
        raise ValueError(f"Cannot process empty {plane_name} plane")


def get_plane_axes(plane_name: str):
    if plane_name not in named_plane_axes:
        raise ValueError(f"Unsupported plane name {plane_name!r}. Expected one of {sorted(named_plane_axes)}.")
    return named_plane_axes[plane_name]


def infer_turbine_position_from_planes(velocity_planes: dict, diameter: float):
    horizontal_points = get_plane_points(velocity_planes["horizontal"])
    vertical_points = get_plane_points(velocity_planes["vertical"])
    return np.array(
        [
            min(horizontal_points[:, 0].min(), vertical_points[:, 0].min()) + 2.0 * float(diameter),
            np.median(vertical_points[:, 1]),
            np.median(horizontal_points[:, 2]),
        ]
    )


def structured_plane_field(plane, plane_name: str, values):
    require_nonempty_plane(plane, plane_name)
    axis_a, axis_b, *_ = get_plane_axes(plane_name)
    points = get_plane_points(plane)
    coord_a = np.round(points[:, axis_a], 12)
    coord_b = np.round(points[:, axis_b], 12)
    return read.to_structured_grid(coord_a, coord_b, values)


def velocity_magnitude_field(plane, plane_name: str):
    vx_name, vy_name, vz_name = read.get_velocity_component_names(plane)
    unique_a, unique_b, vx2d, counts = structured_plane_field(plane, plane_name, read.get_point_array(plane, vx_name))
    _, _, vy2d, _ = structured_plane_field(plane, plane_name, read.get_point_array(plane, vy_name))
    _, _, vz2d, _ = structured_plane_field(plane, plane_name, read.get_point_array(plane, vz_name))
    values = physics.compute_velocity_magnitude(vx2d, vy2d, vz2d)
    values[counts == 0] = np.nan
    return unique_a, unique_b, values


plane_axes = {"xplane": (1, 2), "yplane": (0, 2), "zplane": (0, 1)}
plane_normal_axis = {"xplane": 0, "yplane": 1, "zplane": 2}
