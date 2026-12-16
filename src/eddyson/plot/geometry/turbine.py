"""HTC turbine geometry, ALM placement and surface-mesh construction."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read

@dataclass(frozen=True)
class htc_turbine_geometry:
    n_blades: int
    body_centerlines: dict[str, np.ndarray]
    blade_body_names: tuple[str, ...]
    hub_body_names: tuple[str, ...]
    blade_radius: np.ndarray
    blade_twist_deg: np.ndarray
    aero_radius: np.ndarray
    aero_chord: np.ndarray
    tower_height: float
    towertop_height: float
    shaft_length: float
    hub_length: float

    @property
    def root_chord(self) -> float:
        if self.aero_chord.size:
            return float(self.aero_chord[0])
        return max(float(self.blade_radius[-1]) * 0.05, 1.0)

    @property
    def tower_radius(self) -> float:
        return max(0.25 * self.root_chord, 0.5)

    @property
    def hub_radius(self) -> float:
        return max(0.35 * self.root_chord, 0.75)

    @property
    def rotor_position_vf(self) -> np.ndarray:
        return np.array(
            [-self.shaft_length, 0.0, self.tower_height + self.towertop_height],
            dtype=float,
        )


def _strip_htc_comment(line: str) -> str:
    return line.split(";", 1)[0].strip()


def _parse_htc_main_bodies_and_aero(htc_file: Path) -> tuple[dict[str, dict], dict]:
    bodies: dict[str, dict] = {}
    aero: dict = {}
    current_body = None
    in_c2_def = False
    in_aero = False

    for raw_line in Path(htc_file).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = _strip_htc_comment(raw_line)
        if not line:
            continue
        lower = line.lower()
        tokens = line.split()

        if lower.startswith("begin main_body"):
            current_body = {"name": None, "copy_main_body": None, "c2_def": []}
            in_c2_def = False
            continue
        if lower.startswith("end main_body"):
            if current_body is not None and current_body["name"]:
                bodies[str(current_body["name"])] = current_body
            current_body = None
            in_c2_def = False
            continue
        if lower.startswith("begin aero"):
            in_aero = True
            continue
        if lower.startswith("end aero"):
            in_aero = False
            continue

        if current_body is not None:
            if lower.startswith("begin c2_def"):
                in_c2_def = True
                continue
            if lower.startswith("end c2_def"):
                in_c2_def = False
                continue
            if lower.startswith("name") and len(tokens) >= 2:
                current_body["name"] = tokens[1]
                continue
            if lower.startswith("copy_main_body") and len(tokens) >= 2:
                current_body["copy_main_body"] = tokens[1]
                continue
            if in_c2_def and lower.startswith("sec") and len(tokens) >= 6:
                current_body["c2_def"].append([float(value) for value in tokens[2:6]])
                continue

        if in_aero:
            if lower.startswith("nblades") and len(tokens) >= 2:
                aero["n_blades"] = int(float(tokens[1]))
            elif lower.startswith("ae_filename") and len(tokens) >= 2:
                aero["ae_filename"] = tokens[1]

    for body in bodies.values():
        copied_name = body.get("copy_main_body")
        if copied_name and not body["c2_def"] and copied_name in bodies:
            body["c2_def"] = list(bodies[copied_name]["c2_def"])

    return bodies, aero


def _resolve_htc_path(htc_file: Path, relative_or_absolute: str, model_path: Path | None) -> Path:
    path = Path(relative_or_absolute)
    if path.is_absolute():
        if not path.exists() and model_path is not None and 'data' in path.parts:
            # Archived HTC files can retain an absolute path from another checkout.
            relocated = Path(model_path).joinpath(*path.parts[path.parts.index('data'):])
            if relocated.is_file():
                return relocated
        return path
    candidates = []
    if model_path is not None:
        candidates.append(Path(model_path) / path)
    candidates.extend([Path(htc_file).parent / path, Path(htc_file).parent.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _float_tokens(line: str) -> list[float]:
    values = []
    for token in _strip_htc_comment(line).replace(",", " ").split():
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def _read_ae_chord_file(ae_file: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    expected_rows = None
    for raw_line in Path(ae_file).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = _strip_htc_comment(raw_line)
        if not line or line.startswith(("-", "#", "$")):
            continue
        nums = _float_tokens(line)
        if expected_rows is None and len(nums) == 2 and int(nums[1]) > 2:
            expected_rows = int(nums[1])
            continue
        if expected_rows is not None and len(nums) >= 2:
            rows.append((float(nums[0]), float(nums[1])))
            if len(rows) >= expected_rows:
                break
    if not rows:
        raise ValueError(f"No aerodynamic radius/chord rows found in {ae_file}.")
    arr = np.array(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def _body_centerline(bodies: dict[str, dict], name: str) -> np.ndarray:
    body = bodies.get(name)
    if body is None or not body.get("c2_def"):
        return np.empty((0, 4), dtype=float)
    return np.array(body["c2_def"], dtype=float)


def _body_names_with_centerline(bodies: dict[str, dict], prefix: str) -> tuple[str, ...]:
    return tuple(
        name
        for name, body in bodies.items()
        if name.lower().startswith(prefix.lower()) and body.get("c2_def")
    )


def load_htc_turbine_geometry(htc_file: Path, model_path: Path | None = None) -> htc_turbine_geometry:
    htc_file = Path(htc_file)
    bodies, aero = _parse_htc_main_bodies_and_aero(htc_file)

    body_centerlines = {
        name: np.array(body["c2_def"], dtype=float)
        for name, body in bodies.items()
        if body.get("c2_def")
    }

    blade = _body_centerline(bodies, "blade1")
    if blade.size == 0:
        blade_name = next((name for name in bodies if name.lower().startswith("blade")), None)
        blade = _body_centerline(bodies, blade_name) if blade_name is not None else blade
    if blade.size == 0:
        raise ValueError(f"No blade c2_def geometry found in {htc_file}.")

    blade_xyz = blade[:, :3]
    blade_radius = np.linalg.norm(blade_xyz - blade_xyz[0], axis=1)
    blade_twist_deg = blade[:, 3]

    ae_filename = aero.get("ae_filename")
    if ae_filename is None:
        aero_radius = blade_radius
        aero_chord = np.full_like(aero_radius, max(float(blade_radius[-1]) * 0.04, 1.0))
    else:
        aero_radius, aero_chord = _read_ae_chord_file(_resolve_htc_path(htc_file, ae_filename, model_path))

    tower = _body_centerline(bodies, "tower")
    towertop = _body_centerline(bodies, "towertop")
    shaft = _body_centerline(bodies, "shaft")
    hub = _body_centerline(bodies, "hub1")

    blade_body_names = _body_names_with_centerline(bodies, "blade")
    hub_body_names = _body_names_with_centerline(bodies, "hub")
    n_blades = int(aero.get("n_blades", max(1, len([name for name in bodies if name.lower().startswith("blade")]))))
    return htc_turbine_geometry(
        n_blades=n_blades,
        body_centerlines=body_centerlines,
        blade_body_names=blade_body_names,
        hub_body_names=hub_body_names,
        blade_radius=blade_radius,
        blade_twist_deg=blade_twist_deg,
        aero_radius=aero_radius,
        aero_chord=aero_chord,
        tower_height=float(np.ptp(tower[:, 2])) if tower.size else 0.0,
        towertop_height=float(np.ptp(towertop[:, 2])) if towertop.size else 0.0,
        shaft_length=float(np.ptp(shaft[:, 2])) if shaft.size else 0.0,
        hub_length=float(np.ptp(hub[:, 2])) if hub.size else 0.0,
    )


def _split_blade_points(blade_points: np.ndarray, hub_center: np.ndarray, n_blades: int) -> list[np.ndarray]:
    if blade_points.size == 0 or n_blades <= 1:
        return [blade_points]

    phi = np.arctan2(blade_points[:, 2] - hub_center[2], blade_points[:, 1] - hub_center[1])
    order = np.argsort(phi)
    phi_sorted = phi[order]
    points_sorted = blade_points[order]

    internal_gaps = np.diff(phi_sorted)
    wrap_gap = phi_sorted[0] + 2.0 * np.pi - phi_sorted[-1]
    all_gaps = np.append(internal_gaps, wrap_gap)
    wrap_index = len(internal_gaps)

    top_gaps = set(np.argsort(all_gaps)[-int(n_blades):])
    split_points = [i + 1 for i in sorted(top_gaps) if i < wrap_index]
    bounds = [0] + split_points + [len(points_sorted)]
    segments = [points_sorted[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    if wrap_index not in top_gaps and len(segments) > 1:
        segments = [np.vstack([segments[-1], segments[0]])] + segments[1:-1]
    return [segment for segment in segments if len(segment) >= 2]


def _make_polyline(points: np.ndarray) -> pv.PolyData:
    mesh = pv.PolyData(points)
    mesh.lines = np.hstack([[len(points)], np.arange(len(points), dtype=int)])
    return mesh


def _make_blade_surface(
    blade_points: np.ndarray,
    hub_center: np.ndarray,
    geometry: htc_turbine_geometry,
    *,
    rotor_axis: np.ndarray,
) -> pv.PolyData | None:
    radial_vectors = blade_points - hub_center
    radial_vectors = radial_vectors - np.outer(radial_vectors @ rotor_axis, rotor_axis)
    radius = np.linalg.norm(radial_vectors, axis=1)
    order = np.argsort(radius)
    blade_points = blade_points[order]
    radial_vectors = radial_vectors[order]
    radius = radius[order]
    keep = np.r_[True, np.diff(radius) > 1.0e-8]
    blade_points = blade_points[keep]
    radial_vectors = radial_vectors[keep]
    radius = radius[keep]
    if len(blade_points) < 2:
        return None

    chord = np.interp(radius, geometry.aero_radius, geometry.aero_chord)
    twist = np.radians(np.interp(radius, geometry.blade_radius, geometry.blade_twist_deg))
    radial_unit = radial_vectors / np.maximum(radius[:, np.newaxis], 1.0e-12)
    tangent = np.cross(rotor_axis, radial_unit)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, np.newaxis], 1.0e-12)
    chord_direction = np.cos(twist)[:, np.newaxis] * tangent - np.sin(twist)[:, np.newaxis] * rotor_axis

    leading_edge = blade_points + 0.5 * chord[:, np.newaxis] * chord_direction
    trailing_edge = blade_points - 0.5 * chord[:, np.newaxis] * chord_direction
    points = np.vstack([leading_edge, trailing_edge])

    n = len(blade_points)
    faces = []
    for i in range(n - 1):
        faces.extend([4, i, i + 1, n + i + 1, n + i])
    return pv.PolyData(points, np.array(faces, dtype=int))


def _unit_vector(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        return np.asarray(fallback, dtype=float)
    return vector / norm


def _basis_from_radial_direction(radial_direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotor_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    radial_direction = np.asarray(radial_direction, dtype=float).copy()
    radial_direction[0] = 0.0
    radial_direction = _unit_vector(radial_direction, np.array([0.0, 0.0, 1.0]))
    tangent = np.cross(rotor_axis, radial_direction)
    tangent = _unit_vector(tangent, np.array([0.0, 1.0, 0.0]))
    return rotor_axis, tangent, radial_direction


def _fallback_blade_directions(n_blades: int) -> list[np.ndarray]:
    angles = np.linspace(0.5 * np.pi, 0.5 * np.pi + 2.0 * np.pi, max(int(n_blades), 1), endpoint=False)
    return [np.array([0.0, np.cos(angle), np.sin(angle)], dtype=float) for angle in angles]


def _blade_radial_directions_from_alm(alm: pv.DataSet, hub_center: np.ndarray, n_blades: int) -> list[np.ndarray]:
    if "Blade" not in alm.point_data:
        return _fallback_blade_directions(n_blades)

    blade_mask = read.get_point_array(alm, "Blade").astype(bool)
    if not np.any(blade_mask):
        return _fallback_blade_directions(n_blades)

    blade_points = read.to_numpy_array(alm.points[blade_mask])
    directions = []
    for blade in _split_blade_points(blade_points, hub_center, n_blades):
        radial_vectors = blade - hub_center
        radial_vectors[:, 0] = 0.0
        radius = np.linalg.norm(radial_vectors, axis=1)
        if radius.size == 0:
            continue
        directions.append(_unit_vector(radial_vectors[int(np.argmax(radius))], np.array([0.0, 0.0, 1.0])))

    if len(directions) < n_blades:
        directions.extend(_fallback_blade_directions(n_blades - len(directions)))
    directions = directions[:n_blades]
    return sorted(directions, key=lambda direction: float(np.arctan2(direction[2], direction[1])))


def _vertical_body_points(centerline: np.ndarray, origin: np.ndarray) -> np.ndarray:
    xyz = np.asarray(centerline[:, :3], dtype=float)
    return origin + np.column_stack((xyz[:, 1], xyz[:, 0], -xyz[:, 2]))


def _shaft_body_points(centerline: np.ndarray, origin: np.ndarray) -> np.ndarray:
    xyz = np.asarray(centerline[:, :3], dtype=float)
    return origin + np.column_stack((-xyz[:, 2], xyz[:, 1], xyz[:, 0]))


def _radial_body_points(centerline: np.ndarray, origin: np.ndarray, radial_direction: np.ndarray) -> np.ndarray:
    rotor_axis, tangent, radial = _basis_from_radial_direction(radial_direction)
    xyz = np.asarray(centerline[:, :3], dtype=float)
    return origin + xyz[:, 0, np.newaxis] * rotor_axis + xyz[:, 1, np.newaxis] * tangent + xyz[:, 2, np.newaxis] * radial


def _tube_from_centerline(points: np.ndarray, radius: float, *, n_sides: int = 24) -> pv.PolyData | None:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return None
    return _make_polyline(points).tube(radius=max(float(radius), 1.0e-6), n_sides=int(n_sides))


def _make_blade_section_rectangles(
    centerline: np.ndarray,
    origin: np.ndarray,
    radial_direction: np.ndarray,
    geometry: htc_turbine_geometry,
) -> pv.PolyData | None:
    if centerline.size == 0:
        return None

    rotor_axis, tangent, radial = _basis_from_radial_direction(radial_direction)
    centers = _radial_body_points(centerline, origin, radial)
    section_radius = np.linalg.norm(centerline[:, :3] - centerline[0, :3], axis=1)
    if len(centers) < 1:
        return None

    chord = np.interp(section_radius, geometry.aero_radius, geometry.aero_chord)
    twist = np.radians(centerline[:, 3])
    chord_direction = np.cos(twist)[:, np.newaxis] * tangent - np.sin(twist)[:, np.newaxis] * rotor_axis

    if len(section_radius) == 1:
        half_span = np.array([0.25 * float(chord[0])], dtype=float)
    else:
        half_span = np.empty_like(section_radius, dtype=float)
        half_span[0] = 0.5 * max(section_radius[1] - section_radius[0], 1.0e-6)
        half_span[-1] = 0.5 * max(section_radius[-1] - section_radius[-2], 1.0e-6)
        if len(section_radius) > 2:
            half_span[1:-1] = 0.25 * np.maximum(section_radius[2:] - section_radius[:-2], 1.0e-6)

    points = []
    faces = []
    for center, local_chord, local_half_span, local_chord_direction in zip(centers, chord, half_span, chord_direction):
        start = len(points)
        points.extend(
            [
                center - local_half_span * radial - 0.5 * local_chord * local_chord_direction,
                center + local_half_span * radial - 0.5 * local_chord * local_chord_direction,
                center + local_half_span * radial + 0.5 * local_chord * local_chord_direction,
                center - local_half_span * radial + 0.5 * local_chord * local_chord_direction,
            ]
        )
        faces.extend([4, start, start + 1, start + 2, start + 3])

    return pv.PolyData(np.asarray(points, dtype=float), np.asarray(faces, dtype=int))


def htc_turbine_meshes(alm_file: Path, geometry: htc_turbine_geometry) -> list[tuple[pv.PolyData, str, str]]:
    alm = pv.read(alm_file)
    hub_mask = read.get_point_array(alm, "Hub").astype(bool) if "Hub" in alm.point_data else np.zeros(alm.n_points, dtype=bool)

    if np.any(hub_mask):
        hub_center = read.to_numpy_array(alm.points[hub_mask]).mean(axis=0)
    elif "Blade" in alm.point_data and np.any(read.get_point_array(alm, "Blade").astype(bool)):
        blade_mask = read.get_point_array(alm, "Blade").astype(bool)
        hub_center = read.to_numpy_array(alm.points[blade_mask]).mean(axis=0)
    else:
        raise ValueError(f"No Hub or Blade points found in {alm_file} for HTC turbine placement.")

    meshes: list[tuple[pv.PolyData, str, str]] = []
    turbine_origin = hub_center - geometry.rotor_position_vf

    tower_centerline = geometry.body_centerlines.get("tower")
    if tower_centerline is not None:
        tower_points = _vertical_body_points(tower_centerline, turbine_origin)
        tower = _tube_from_centerline(tower_points, geometry.tower_radius, n_sides=32)
        if tower is not None:
            meshes.append((tower, "#777777", "HTC tower"))
        tower_end = tower_points[-1]
    else:
        tower_end = turbine_origin.copy()

    towertop_centerline = geometry.body_centerlines.get("towertop")
    if towertop_centerline is not None:
        towertop_points = _vertical_body_points(towertop_centerline, tower_end)
        towertop = _tube_from_centerline(towertop_points, 0.75 * geometry.tower_radius, n_sides=24)
        if towertop is not None:
            meshes.append((towertop, "#666666", "HTC towertop"))
        towertop_end = towertop_points[-1]
    else:
        towertop_end = tower_end.copy()

    shaft_centerline = geometry.body_centerlines.get("shaft")
    if shaft_centerline is not None:
        shaft_points = _shaft_body_points(shaft_centerline, towertop_end)
        shaft = _tube_from_centerline(shaft_points, 0.55 * geometry.hub_radius, n_sides=24)
        if shaft is not None:
            meshes.append((shaft, "#555555", "HTC shaft"))

    blade_count = max(int(geometry.n_blades), len(geometry.blade_body_names), len(geometry.hub_body_names), 1)
    blade_directions = _blade_radial_directions_from_alm(alm, hub_center, blade_count)

    hub_end_by_index: list[np.ndarray] = []
    for index in range(blade_count):
        hub_name = geometry.hub_body_names[index % len(geometry.hub_body_names)] if geometry.hub_body_names else None
        hub_centerline = geometry.body_centerlines.get(hub_name) if hub_name is not None else None
        if hub_centerline is None:
            hub_end_by_index.append(hub_center)
            continue
        hub_points = _radial_body_points(hub_centerline, hub_center, blade_directions[index])
        hub = _tube_from_centerline(hub_points, geometry.hub_radius, n_sides=20)
        if hub is not None:
            meshes.append((hub, "#444444", f"HTC {hub_name}"))
        hub_end_by_index.append(hub_points[-1])

    blade_body_names = geometry.blade_body_names or tuple(f"blade{i + 1}" for i in range(blade_count))
    for index, blade_name in enumerate(blade_body_names[:blade_count]):
        blade_centerline = geometry.body_centerlines.get(blade_name)
        if blade_centerline is None:
            continue
        blade_surface = _make_blade_section_rectangles(
            blade_centerline,
            hub_end_by_index[index],
            blade_directions[index],
            geometry,
        )
        if blade_surface is not None:
            meshes.append((blade_surface, "#111111", f"HTC {blade_name}"))
    return meshes
