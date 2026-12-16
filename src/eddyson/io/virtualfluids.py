"""VirtualFluids VTK file discovery, loading and array extraction."""

from reference_repos.eddyson.src.eddyson.io.json import read_json
from pathlib import Path
from reference_repos.eddyson.src.eddyson.io.paths import output_directory
from collections import defaultdict
import re

import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.flow import fields as physics


def make_name_partial(prefix: str, process_id: int, t: int):
    return prefix + f"_bin_ID_{process_id}_t_{t}.vtk.bin.vtu"


def make_name_binary(prefix: str, level: int, process_id: int, part: int, t: int):
    return prefix + f"_bin_lev_{level}_ID_{process_id}_Part_{part}_t_{t}.vtk.bin.vtu"


def read_partial_file(output_dir: Path, prefix: str, process_id: int, t: int):
    return pv.read(output_dir / make_name_partial(prefix, process_id, t))


def read_binary_file(output_dir: Path, prefix: str, level: int, process_id: int, part: int, t: int):
    return pv.read(output_dir / make_name_binary(prefix, level, process_id, part, t))


def get_domain_size(domain: pv.UnstructuredGrid):
    delta_x = (domain.get_cell(0).points[1] - domain.get_cell(0).points[0])[0]
    domain_size = [domain.bounds[2 * i + 1] - domain.bounds[2 * i] for i in range(3)]
    nx = int(domain_size[0] / delta_x) + 1
    ny = int(domain_size[1] / delta_x) + 1
    nz = int(domain_size[2] / delta_x) + 1
    return nx, ny, nz


def get_probe_size(plane: pv.UnstructuredGrid):
    delta_x = max(plane.points[1] - plane.points[0])
    domain_size = [plane.bounds[2 * i + 1] - plane.bounds[2 * i] for i in range(3)]
    nx = int(domain_size[0] / delta_x) + 1
    ny = int(domain_size[1] / delta_x) + 1
    nz = int(domain_size[2] / delta_x) + 1
    return nx, ny, nz


def get_array_from_domain(domain: pv.UnstructuredGrid, array_name: str):
    nx, ny, nz = get_domain_size(domain)
    return domain.get_array(array_name)[1:].reshape((nz + 2, ny + 2, nx + 2))[1:-1, 1:-1, 1:-1].swapaxes(0, 2)


def get_array_from_probe(probe: pv.UnstructuredGrid, array_name: str):
    nx, ny, nz = get_probe_size(probe)
    return probe.get_array(array_name).reshape((nz, ny, nx)).swapaxes(0, 2)


_binary_file_pattern = re.compile(
    r"^(?P<prefix>.+)_bin_lev_(?P<level>\d+)_ID_(?P<process_id>\d+)_Part_(?P<part>\d+)_t_(?P<t>\d+)\.vtk\.bin\.vtu$"
)


def parse_binary_file_name(file_name: str):
    match = _binary_file_pattern.match(str(file_name))
    if not match:
        return None
    groups = match.groupdict()
    return {
        "prefix": groups["prefix"],
        "level": int(groups["level"]),
        "process_id": int(groups["process_id"]),
        "part": int(groups["part"]),
        "t": int(groups["t"]),
    }


def split_plane_prefix(prefix: str, minus_suffix: str = "__m1", plus_suffix: str = "__p1"):
    if prefix.endswith(minus_suffix):
        return prefix[: -len(minus_suffix)], -1
    if prefix.endswith(plus_suffix):
        return prefix[: -len(plus_suffix)], +1
    return prefix, 0


def to_numpy_array(values, dtype=float):
    """Return a plain NumPy copy without PyVista/VTK array metadata."""
    return np.array(values, dtype=dtype, copy=True)


def get_point_array(probe: pv.UnstructuredGrid, array_name: str):
    return to_numpy_array(probe.get_array(array_name))


def get_velocity_component_names(probe: pv.UnstructuredGrid):
    required = ("vx", "vy", "vz")
    missing = [name for name in required if name not in probe.point_data]
    if missing:
        raise ValueError(f"Missing instantaneous velocity arrays {missing} in probe.")
    return required


def get_pressure_array_from_probe(probe: pv.UnstructuredGrid):
    names_lower = {name.lower(): name for name in probe.point_data.keys()}
    for key in ("pressure", "press", "p"):
        if key in names_lower:
            return get_point_array(probe, names_lower[key]), "pressure"
    if "rho" in names_lower:
        return get_point_array(probe, names_lower["rho"]), "rho"
    return None, None


def to_structured_grid(coord_a, coord_b, values):
    unique_a = np.sort(np.unique(coord_a))
    unique_b = np.sort(np.unique(coord_b))
    idx_a = np.searchsorted(unique_a, coord_a)
    idx_b = np.searchsorted(unique_b, coord_b)
    sums = np.zeros((unique_a.size, unique_b.size), dtype=float)
    counts = np.zeros_like(sums)
    np.add.at(sums, (idx_a, idx_b), to_numpy_array(values))
    np.add.at(counts, (idx_a, idx_b), 1.0)
    grid = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return unique_a, unique_b, grid, counts


def get_plane_probe_names(data_path: Path, plane_axis: str) -> list[Path]:
    data_path = Path(data_path)
    files = sorted(data_path.glob(f"{plane_axis}_plane_bin_ID_0_t_*.vtk.pvtu"))
    if files:
        return files
    return sorted(data_path.glob(f"{plane_axis}_plane_bin_lev_*_ID_0_Part_*_t_*.vtk.bin.vtu"))


def get_binary_file_names(
    data_path: Path,
    *,
    prefix: str | None = None,
    level: int | None = None,
    process_id: int | None = None,
    part: int | None = None,
) -> list[Path]:
    data_path = Path(data_path)
    files = []
    for path in data_path.glob("*_bin_lev_*_ID_*_Part_*_t_*.vtk.bin.vtu"):
        info = parse_binary_file_name(path.name)
        if info is None:
            continue
        if prefix is not None and info["prefix"] != prefix:
            continue
        if level is not None and info["level"] != int(level):
            continue
        if process_id is not None and info["process_id"] != int(process_id):
            continue
        if part is not None and info["part"] != int(part):
            continue
        files.append(path)
    return sorted(files, key=lambda path: (_get_timestep(path), _get_level(path), path.name))


def get_latest_binary_file(
    data_path: Path,
    *,
    prefix: str | None = None,
    level: int | None = None,
    process_id: int | None = None,
    part: int | None = None,
) -> Path:
    files = get_binary_file_names(
        data_path,
        prefix=prefix,
        level=level,
        process_id=process_id,
        part=part,
    )
    if not files:
        raise FileNotFoundError(f"No binary VTU files found in {Path(data_path)}")
    return files[-1]


def _get_timestep(path: Path) -> int:
    return int(path.name.split("_t_")[1].split(".")[0])


def _get_level(path: Path) -> int:
    if "_lev_" not in path.name:
        return -1
    return int(path.name.split("_lev_")[1].split("_")[0])


def get_latest_plane_probe_name(data_path: Path, plane_axis: str) -> Path:
    files = get_plane_probe_names(data_path, plane_axis)
    if not files:
        raise FileNotFoundError(f"No {plane_axis}-plane probe files found in {Path(data_path)}")
    return max(files, key=lambda path: (_get_timestep(path), _get_level(path)))


def get_plane_probe_name(data_path: Path, plane_axis: str) -> Path:
    return get_latest_plane_probe_name(data_path, plane_axis)


def load_latest_plane_probe(data_path: Path, plane_axis: str):
    return pv.read(get_latest_plane_probe_name(data_path, plane_axis))


def load_last_velocity_field(data_path: Path, plane_axis: str):
    return load_latest_plane_probe(data_path, plane_axis)


def load_velocity_planes_from_files(frontal_file: Path, horizontal_file: Path, vertical_file: Path):
    return {
        "frontal": pv.read(frontal_file),
        "horizontal": pv.read(horizontal_file),
        "vertical": pv.read(vertical_file),
    }


def load_velocity_planes(data_path: Path):
    return {
        "frontal": load_latest_plane_probe(data_path, "x"),
        "vertical": load_latest_plane_probe(data_path, "y"),
        "horizontal": load_latest_plane_probe(data_path, "z"),
    }


def parse_timestep(path: Path) -> int:
    return int(Path(path).name.split("_t_")[1].split(".")[0])


default_field_pattern = "hawc2_bin_lev_0_ID_0_Part_1_t_*.vtk.bin.vtu"
default_alm_pattern = "ALM_ID_0_t_*.bin.vtu"
default_velocity_components = ("vx1", "vx2", "vx3")


def field_files(directory, pattern=default_field_pattern):
    if pattern == default_field_pattern:
        return get_binary_file_names(directory, prefix="hawc2", level=0, process_id=0, part=1)
    return sorted(Path(directory).glob(pattern), key=parse_timestep)


def alm_files(directory, pattern=default_alm_pattern):
    directory = Path(directory)
    alm_path = next((path for path in (directory / 'alm', output_directory(directory, 'alm')) if path.is_dir()), directory)
    return sorted(alm_path.glob(pattern), key=parse_timestep)


def matching_alm_file(directory, timestep, pattern=default_alm_pattern):
    files = alm_files(directory, pattern)
    if not files:
        return None
    eligible = [path for path in files if parse_timestep(path) <= int(timestep)]
    return eligible[-1] if eligible else files[0]


def load_field(path):
    return pv.read(path)


def add_velocity_vector(field, components=default_velocity_components, *, velocity_name="velocity"):
    """Assemble the VF scalar components into a vector for VTK derivatives."""
    missing = [name for name in components if name not in field.point_data]
    if missing:
        raise ValueError(f"Missing velocity components {missing} in field point data.")
    velocity = np.column_stack([get_point_array(field, name) for name in components])
    field = field.copy(deep=False)
    field.point_data.clear()
    field.point_data[velocity_name] = velocity
    return field


def snapshot_files(directory, level=None, *, prefix=None, start=0, require_complete=False):
    """Group numeric timesteps at one refinement level, across all MPI pieces.

    A prefix may identify any solver case. Set require_complete to reject
    sequences whose process/part inventory changes between snapshots.
    """
    directory = Path(directory)
    field_path = output_directory(directory, 'fields')
    if not field_path.is_dir():
        field_path = directory
    files = get_binary_file_names(field_path, prefix=prefix)
    if not files:
        raise FileNotFoundError(f'No volume snapshots in {directory}')
    prefixes = {parse_binary_file_name(path.name)['prefix'] for path in files}
    if len(prefixes) > 1:
        raise ValueError(f'Multiple volume prefixes {sorted(prefixes)}; select one explicitly')
    if level is None:
        level = max(parse_binary_file_name(path.name)['level'] for path in files)
    snapshots = {}
    for path in files:
        info = parse_binary_file_name(path.name)
        if info['level'] == level and info['t'] >= start:
            snapshots.setdefault(info['t'], []).append(path)
    if not snapshots:
        raise ValueError(f'No volume files for mesh level {level}')
    snapshots = dict(sorted(snapshots.items()))
    if require_complete:
        inventories = [{(info['process_id'], info['part']) for path in paths
                        for info in [parse_binary_file_name(path.name)]} for paths in snapshots.values()]
        if any(inventory != inventories[0] for inventory in inventories):
            raise ValueError(f'Incomplete MPI/part snapshot sequence in {directory}')
    return level, snapshots


def read_snapshot(paths, *, components=default_velocity_components):
    """Merge every native piece before calculating derivatives or surfaces."""
    pieces = [pv.read(path) for path in paths]
    if not pieces:
        raise ValueError('A snapshot needs at least one volume file')
    for piece in pieces:
        missing = [name for name in components if name not in piece.point_data]
        if missing:
            raise ValueError(f'Missing velocity components {missing}')
    field = pv.merge(pieces, merge_points=True)
    field['velocity'] = np.column_stack([np.asarray(field[name]) for name in components])
    return field


def pressure(field, *, source='pressure', velocity_ratio=None, density_ratio=1.0, reference=0.0):
    """Read SI pressure or explicitly convert probe/lattice density to Pa.

    source='volume_density' reads rho already scaled to Pa by VF's volume writer.
    source='probe_density' reads rho scaled only by VF's density ratio.
    source='lattice_density' needs both physical unit ratios from the run.
    """
    from reference_repos.eddyson.src.eddyson.flow.pressure import pressure_from_density

    if source == 'pressure':
        values, kind = get_pressure_array_from_probe(field)
        if kind != 'pressure':
            raise ValueError('No SI pressure array; select the density convention explicitly')
        return values + reference
    if source not in ('volume_density', 'probe_density', 'lattice_density'):
        raise ValueError(f'Unknown pressure source: {source}')
    values = get_point_array(field, 'rho')
    if source == 'volume_density':
        return values + reference
    if velocity_ratio is None:
        raise ValueError('Density conversion requires the physical velocity_ratio')
    ratio = density_ratio if source == 'lattice_density' else 1.0
    return pressure_from_density(values, velocity_ratio, density_ratio=ratio, reference=reference)


def snapshot_hub(directory, timestep, *, placement_file=None):
    """Read an ALM hub; optionally use saved placement for a stationary rotor."""
    directory = Path(directory)
    alm_path = next((path for path in (directory / 'alm', output_directory(directory, 'alm')) if path.is_dir()), directory)
    try:
        alm = pv.read(alm_path / f'ALM_ID_0_t_{timestep}.bin.vtu')
    except FileNotFoundError:
        if placement_file is None:
            raise
        print('Using saved stationary rotor placement')
        return np.asarray(read_json(Path(placement_file))['rotor_centers'][0])
    hub_mask = get_point_array(alm, 'Hub').astype(bool)
    if not hub_mask.any():
        raise ValueError('The matching ALM snapshot contains no hub')
    return np.asarray(alm.points)[hub_mask].mean(axis=0)


def _load_plane_group(task):
    from reference_repos.eddyson.src.eddyson.plot.geometry import planes
    plane_kind, prefix, timestep, piece_files, need_velocity, need_pressure, need_tke = task
    axis_a, axis_b = planes.plane_axes[plane_kind]
    normal_axis = planes.plane_normal_axis[plane_kind]

    pts, vx, vy, vz = [], [], [], []
    vxv, vyv, vzv = [], [], []
    pressure_vals = []
    pressure_kinds = set()

    has_vars = bool(need_tke)
    has_full_pressure = bool(need_pressure)

    for binary_file, info in sorted(piece_files, key=lambda x: (x[1]["level"], x[1]["process_id"], x[1]["part"])):
        probe = read_binary_file(binary_file.parent, prefix, info["level"], info["process_id"], info["part"], timestep)

        vx_name, vy_name, vz_name = get_velocity_component_names(probe)
        pts.append(to_numpy_array(probe.points))
        vx.append(get_point_array(probe, vx_name))
        vy.append(get_point_array(probe, vy_name))
        vz.append(get_point_array(probe, vz_name))

        if need_pressure:
            p_arr, p_kind = get_pressure_array_from_probe(probe)
            if p_arr is None or p_kind is None:
                has_full_pressure = False
                pressure_kinds.add("missing")
            else:
                pressure_kinds.add(str(p_kind))
                if str(p_kind) == "pressure":
                    pressure_vals.append(to_numpy_array(p_arr))
                else:
                    has_full_pressure = False

        if need_tke:
            if all(name in probe.point_data for name in ("vx_var", "vy_var", "vz_var")):
                vxv.append(get_point_array(probe, "vx_var"))
                vyv.append(get_point_array(probe, "vy_var"))
                vzv.append(get_point_array(probe, "vz_var"))
            else:
                has_vars = False

    if not pts:
        return (plane_kind, prefix, int(timestep)), None

    points = np.concatenate(pts)
    coord_a = np.round(points[:, axis_a], 12)
    coord_b = np.round(points[:, axis_b], 12)

    unique_a, unique_b, vx2d, counts = to_structured_grid(coord_a, coord_b, np.concatenate(vx))
    _, _, vy2d, _ = to_structured_grid(coord_a, coord_b, np.concatenate(vy))
    _, _, vz2d, _ = to_structured_grid(coord_a, coord_b, np.concatenate(vz))

    u_mag = pressure = tke = None
    if need_velocity:
        u_mag = physics.compute_velocity_magnitude(vx2d, vy2d, vz2d)
        u_mag[counts == 0] = np.nan

    if need_pressure and has_full_pressure and pressure_kinds == {"pressure"} and len(pressure_vals) == len(pts):
        _, _, pressure, _ = to_structured_grid(coord_a, coord_b, np.concatenate(pressure_vals))
        pressure[counts == 0] = np.nan

    if need_tke and has_vars and len(vxv) == len(pts):
        _, _, vxv2d, _ = to_structured_grid(coord_a, coord_b, np.concatenate(vxv))
        _, _, vyv2d, _ = to_structured_grid(coord_a, coord_b, np.concatenate(vyv))
        _, _, vzv2d, _ = to_structured_grid(coord_a, coord_b, np.concatenate(vzv))
        tke = physics.compute_turbulent_kinetic_energy(vxv2d, vyv2d, vzv2d)
        tke[counts == 0] = np.nan

    return (plane_kind, prefix, int(timestep)), {
        "plane_kind": plane_kind,
        "prefix": prefix,
        "timestep": int(timestep),
        "axis_a": axis_a,
        "axis_b": axis_b,
        "normal_axis": normal_axis,
        "normal_coord": float(np.nanmedian(points[:, normal_axis])),
        "coord_a": unique_a,
        "coord_b": unique_b,
        "vx2d": vx2d,
        "vy2d": vy2d,
        "vz2d": vz2d,
        "u_mag": u_mag,
        "p": pressure,
        "tke": tke,
        "pressure_kinds": sorted(pressure_kinds),
    }


def load_horizontal_probes(directory, timestep=None, *, placement_file=None):
    """Read the latest horizontal probe snapshot independently of volume output."""
    directory = Path(directory)
    files = defaultdict(list)
    for path in get_binary_file_names(directory / 'planes', prefix='z_plane'):
        info = parse_binary_file_name(path.name)
        files[info['t'], info['level']].append((path, info))
    if not files:
        return []
    if timestep is None:
        timestep = max(t for t, _ in files)
    try:
        hub = snapshot_hub(directory, timestep, placement_file=placement_file)
    except FileNotFoundError as error:
        print(error)
        return []
    probes = []
    for (t, level), pieces in sorted(files.items()):
        if t != timestep:
            continue
        slab = pv.merge([read_binary_file(path.parent, info['prefix'], level,
                        info['process_id'], info['part'], t) for path, info in pieces],
                        merge_points=False)
        slab.points = np.asarray(slab.points) - hub
        probes.append(slab)
    print(f'VF probes: timestep {timestep}; statistics are not exact hub-height slices')
    return probes
