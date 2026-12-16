"""Wake-plane extraction and normalized downstream velocity profiles."""
from __future__ import annotations

import numpy as np

from reference_repos.eddyson.src.eddyson.io import virtualfluids as read


def get_center_planes(field, turbine_position):
    turbine_position = np.array(turbine_position, dtype=float, copy=True)
    center_planes = {
        "horizontal": field.slice(normal="z", origin=turbine_position),
        "vertical": field.slice(normal="y", origin=turbine_position),
    }
    empty = [name for name, plane in center_planes.items() if plane.n_points == 0]
    if empty:
        raise ValueError(
            f"Center-plane slice(s) {empty} contain no points. "
            "For saved plane probe outputs, load the z/y probes directly with load_velocity_planes(data_path)."
        )
    return center_planes


def get_velocity_x_name(point_data):
    for name in ("vx", "vx1"):
        if name in point_data:
            return name
    raise KeyError("No x-velocity array found. Expected one of: vx, vx1")


def extract_nearest_x_plane_profile(plane, x, coordinate_axis, center, diameter, u_inf, n_points):
    points = read.to_numpy_array(plane.points)
    x_values = np.unique(points[:, 0])
    nearest_x = x_values[np.argmin(np.abs(x_values - x))]
    if len(x_values) > 1:
        x_tolerance = 0.5 * np.min(np.diff(x_values))
    else:
        x_tolerance = 1e-12

    mask = np.isclose(points[:, 0], nearest_x, atol=x_tolerance)
    order = np.argsort(points[mask, coordinate_axis])
    coordinate = (points[mask, coordinate_axis][order] - center) / diameter
    vx = read.to_numpy_array(plane.point_data[get_velocity_x_name(plane.point_data)])[mask][order] / u_inf

    if n_points is not None and len(coordinate) > n_points:
        indices = np.linspace(0, len(coordinate) - 1, n_points).round().astype(int)
        coordinate = coordinate[indices]
        vx = vx[indices]

    return coordinate, vx


def sample_vx_line(field, start, stop, coordinate_axis, center, diameter, u_inf, n_points):
    line = field.sample_over_line(start, stop, resolution=n_points - 1)
    valid = line.point_data.get("vtkValidPointMask", np.ones(line.n_points, dtype=bool))
    mask = read.to_numpy_array(valid, dtype=bool)
    points = read.to_numpy_array(line.points)
    coordinate = (points[mask, coordinate_axis] - center) / diameter
    vx = read.to_numpy_array(line.point_data[get_velocity_x_name(line.point_data)])[mask] / u_inf
    return coordinate, vx


def extract_wake_profiles(field, turbine_position, diameter, downstream_d=(1, 5, 10), u_inf=1.0, n_points=400):
    x0, y0, z0 = np.array(turbine_position, dtype=float, copy=True)
    profiles = {}
    for x_d in downstream_d:
        x = x0 + x_d * diameter
        if isinstance(field, dict):
            profiles[x_d] = {
                "y": extract_nearest_x_plane_profile(field["horizontal"], x, 1, y0, diameter, u_inf, n_points),
                "z": extract_nearest_x_plane_profile(field["vertical"], x, 2, z0, diameter, u_inf, n_points),
            }
        else:
            profiles[x_d] = {
                "y": sample_vx_line(field, (x, field.bounds[2], z0), (x, field.bounds[3], z0), 1, y0, diameter, u_inf, n_points),
                "z": sample_vx_line(field, (x, y0, field.bounds[4]), (x, y0, field.bounds[5]), 2, z0, diameter, u_inf, n_points),
            }
    return profiles
