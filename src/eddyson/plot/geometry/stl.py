"""Build STL components from explicit HTC geometry and native ALM output."""
from pathlib import Path
import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.plot.geometry import turbine as geometry_utils
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read

def rotated_blade_directions(n_blades: int, azimuth_deg: float) -> list[np.ndarray]:
    """Return qcriterion's fallback blade directions rotated around the rotor axis."""
    azimuth = np.radians(float(azimuth_deg))
    cos_azimuth = np.cos(azimuth)
    sin_azimuth = np.sin(azimuth)
    directions = []
    for direction in geometry_utils._fallback_blade_directions(n_blades):
        _, y, z = direction
        directions.append(
            np.array(
                [0.0, cos_azimuth * y - sin_azimuth * z, sin_azimuth * y + cos_azimuth * z],
                dtype=float,
            )
        )
    return directions

def latest_alm_file(raw_dir: Path) -> Path:
    """Return the ALM file with the largest timestep."""
    alm_files = sorted(raw_dir.glob(read.default_alm_pattern), key=read.parse_timestep)
    if not alm_files:
        raise FileNotFoundError(
            f"No ALM files matching {read.default_alm_pattern!r} found in {raw_dir}."
        )
    return alm_files[-1]

def read_rot_position(rot_file: Path, turbine_index: int) -> np.ndarray:
    positions = np.atleast_2d(np.genfromtxt(rot_file, comments="#", delimiter=","))
    if turbine_index < 0 or turbine_index >= len(positions):
        raise IndexError(
            f"turbine_index={turbine_index} is out of range for {rot_file} "
            f"with {len(positions)} turbine(s)."
        )
    return np.asarray(positions[turbine_index, 1:4], dtype=float)

def alm_hub_center(alm_file: Path) -> np.ndarray:
    alm = pv.read(alm_file)
    if "Hub" in alm.point_data:
        hub_mask = np.asarray(alm.point_data["Hub"]).astype(bool)
        if np.any(hub_mask):
            return np.asarray(alm.points[hub_mask]).mean(axis=0)
    if "Blade" in alm.point_data:
        blade_mask = np.asarray(alm.point_data["Blade"]).astype(bool)
        if np.any(blade_mask):
            return np.asarray(alm.points[blade_mask]).mean(axis=0)
    raise ValueError(f"No Hub or Blade points found in {alm_file}.")

def translate_parts(
    parts: list[tuple[pv.PolyData, str]],
    offset: np.ndarray,
) -> list[tuple[pv.PolyData, str]]:
    return [(mesh.translate(offset, inplace=False), label) for mesh, label in parts]

def make_turbine_parts_from_alm(
    geometry: geometry_utils.htc_turbine_geometry,
    alm_file: Path,
) -> list[tuple[pv.PolyData, str]]:
    """Use the exact qcriterion path for ALM placement and blade orientation."""
    return [
        (mesh, label.removeprefix("HTC "))
        for mesh, _color, label in geometry_utils.htc_turbine_meshes(alm_file, geometry)
    ]

def make_turbine_parts(
    geometry: geometry_utils.htc_turbine_geometry,
    origin: np.ndarray,
    azimuth_deg: float,
) -> list[tuple[pv.PolyData, str]]:
    """Build the same HTC-derived turbine components used by the qcriterion plotter."""
    parts: list[tuple[pv.PolyData, str]] = []

    tower_end = origin.copy()
    tower_centerline = geometry.body_centerlines.get("tower")
    if tower_centerline is not None:
        tower_points = geometry_utils._vertical_body_points(tower_centerline, origin)
        tower = geometry_utils._tube_from_centerline(tower_points, geometry.tower_radius, n_sides=32)
        if tower is not None:
            parts.append((tower, "tower"))
        tower_end = tower_points[-1]

    towertop_end = tower_end.copy()
    towertop_centerline = geometry.body_centerlines.get("towertop")
    if towertop_centerline is not None:
        towertop_points = geometry_utils._vertical_body_points(towertop_centerline, tower_end)
        towertop = geometry_utils._tube_from_centerline(
            towertop_points,
            0.75 * geometry.tower_radius,
            n_sides=24,
        )
        if towertop is not None:
            parts.append((towertop, "towertop"))
        towertop_end = towertop_points[-1]

    hub_center = origin + geometry.rotor_position_vf
    shaft_centerline = geometry.body_centerlines.get("shaft")
    if shaft_centerline is not None:
        shaft_points = geometry_utils._shaft_body_points(shaft_centerline, towertop_end)
        shaft = geometry_utils._tube_from_centerline(
            shaft_points,
            0.55 * geometry.hub_radius,
            n_sides=24,
        )
        if shaft is not None:
            parts.append((shaft, "shaft"))
        hub_center = shaft_points[-1]

    blade_count = max(
        int(geometry.n_blades),
        len(geometry.blade_body_names),
        len(geometry.hub_body_names),
        1,
    )
    blade_directions = rotated_blade_directions(blade_count, azimuth_deg)

    hub_end_by_index: list[np.ndarray] = []
    for index in range(blade_count):
        hub_name = (
            geometry.hub_body_names[index % len(geometry.hub_body_names)]
            if geometry.hub_body_names
            else None
        )
        hub_centerline = geometry.body_centerlines.get(hub_name) if hub_name is not None else None
        if hub_centerline is None:
            hub_end_by_index.append(hub_center)
            continue
        hub_points = geometry_utils._radial_body_points(
            hub_centerline,
            hub_center,
            blade_directions[index],
        )
        hub = geometry_utils._tube_from_centerline(hub_points, geometry.hub_radius, n_sides=20)
        if hub is not None:
            parts.append((hub, hub_name))
        hub_end_by_index.append(hub_points[-1])

    if geometry.blade_body_names:
        for index in range(blade_count):
            blade_name = geometry.blade_body_names[index % len(geometry.blade_body_names)]
            blade_centerline = geometry.body_centerlines.get(blade_name)
            if blade_centerline is None:
                continue
            blade = geometry_utils._make_blade_section_rectangles(
                blade_centerline,
                hub_end_by_index[index],
                blade_directions[index],
                geometry,
            )
            if blade is not None:
                parts.append((blade, blade_name))

    if not parts:
        raise ValueError("The HTC file did not contain any supported turbine main-body geometry.")
    return parts

def merge_parts(parts: list[tuple[pv.PolyData, str]]) -> pv.PolyData:
    """Combine turbine components into the triangulated surface required by STL."""
    combined = parts[0][0]
    if len(parts) > 1:
        combined = combined.merge([mesh for mesh, _ in parts[1:]], merge_points=False)
    return combined.extract_surface(algorithm=None).triangulate()
