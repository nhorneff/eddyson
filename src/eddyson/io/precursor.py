"""Neutral-ABL scalar histories and synchronized precursor plane snapshots."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyvista as pv

from reference_repos.eddyson.src.eddyson.io.virtualfluids import get_binary_file_names, parse_binary_file_name, to_structured_grid


def probe_series(directory, prefix):
    """Group native pieces by the coarse timestep written in their filenames."""
    directory = Path(directory)
    if (directory / 'planes').is_dir():
        directory /= 'planes'
    groups = defaultdict(list)
    for path in get_binary_file_names(directory, prefix=prefix):
        groups[parse_binary_file_name(path.name)['t']].append(path)
    return dict(sorted(groups.items()))


def precursor_statistics(directory, options, heights):
    """Reduce horizontal statistics to scalar histories; variances are kinematic."""
    groups = probe_series(directory, 'mean')
    if not groups:
        raise FileNotFoundError(f'No mean planar probes in {directory}; enable precursor_write_diagnostics')
    heights = np.asarray(heights, dtype=float)
    names = ('vx', 'vy', 'vz', 'vxvx', 'vyvy', 'vzvz', 'vxvz', 'SGSFluxXZ')
    quantities = [name + '_spatialMean' for name in names]
    output = defaultdict(list)
    for step, pieces in groups.items():
        table = read_planar_profile(pieces, quantities)
        z, values = table[:, 0], table[:, 1:]
        if len(z) < 2 or not np.isfinite(values).all() or np.any(np.diff(z) <= 0):
            raise ValueError(f'Invalid planar statistics at timestep {step}')
        if heights.min() < z[0] or heights.max() > z[-1]:
            raise ValueError(f'Sampling heights must lie within saved fluid planes [{z[0]:g}, {z[-1]:g}] m')
        # Cell-center quadrature across the full depth; fine/coarse overlap is
        # removed by the same reader used to export the prescribed mean inflow.
        edges = np.r_[options.minimum[2], (z[:-1]+z[1:])/2, options.maximum[2]]
        weights = np.diff(edges) / options.height
        mean, variance = values[:, :3], values[:, 3:6]
        if np.any(variance < -1e-7):
            raise ValueError(f'Negative resolved velocity variance at timestep {step}')
        variance = np.maximum(variance, 0)
        viscous = options.viscosity * np.gradient(mean[:, 0], z)
        total_shear = -values[:, 6] - values[:, 7] + viscous
        target_shear = options.friction_velocity**2 * (1-(z-options.minimum[2])/options.height)
        output['time'].append(step * options.timestep)
        output['bulk_velocity'].append(weights @ mean[:, 0])
        output['mean_tke'].append(weights @ (0.5*variance.sum(axis=1)))
        output['mean_ke'].append(weights @ (0.5*((mean**2).sum(axis=1)+variance.sum(axis=1))))
        output['stress_rms_error'].append(np.sqrt(weights @ ((total_shear-target_shear)**2)) / options.friction_velocity**2)
        output['velocity'].append(np.column_stack([np.interp(heights, z, column) for column in mean.T]))
        output['variance'].append(np.column_stack([np.interp(heights, z, column) for column in variance.T]))
        output['resolved_shear'].append(np.interp(heights, z, -values[:, 6]))
        output['sgs_shear'].append(np.interp(heights, z, -values[:, 7]))
        output['total_shear'].append(np.interp(heights, z, total_shear))
    output = {key: np.asarray(value) for key, value in output.items()}
    output['heights'] = heights
    output['intensity'] = np.divide(np.sqrt(output['variance'][:, :, 0]), np.abs(output['velocity'][:, :, 0]),
                                    out=np.full_like(output['velocity'][:, :, 0], np.nan),
                                    where=np.abs(output['velocity'][:, :, 0]) > 1e-10)
    return output


def wall_statistics(directory, simulation_end):
    """Read the finest nonempty wall probe in native float32 or float64 precision.

    VF's supplied TimeseriesProbeReader assumes float32 although its writer uses
    native real. Detect precision using increasing physical timestamps instead.
    Native cumulative wall columns are intentionally unused; window means are
    calculated from the saved spatial means in postprocessing.
    """
    directory = Path(directory)
    if (directory / 'points').is_dir():
        directory /= 'points'
    paths = sorted(directory.glob('wallModelProbe_timeseries_lev_*_ID_0.txt'),
                   key=lambda path: int(path.name.split('_lev_')[1].split('_')[0]), reverse=True)
    for path in paths:
        with path.open('rb') as stream:
            stream.readline()
            names = [name.strip() for name in stream.readline().decode().split(':', 1)[1].split(',') if name.strip()]
            stream.readline()
            count = int(stream.readline())
            stream.readline()
            for _ in range(count):
                stream.readline()
            payload = stream.read()
        if not payload:
            continue
        if count != 1:
            raise ValueError(f'Expected a spatially reduced single-point wall probe: {path}')
        for dtype in ('<f4', '<f8'):
            row_bytes = (len(names)+1) * np.dtype(dtype).itemsize
            if len(payload) % row_bytes:
                continue
            data = np.frombuffer(payload, dtype=dtype).reshape(-1, len(names)+1).astype(float)
            time = data[:, 0]
            if (np.isfinite(time).all() and np.all(time > 0) and np.all(np.diff(time) > 0)
                    and time[-1] <= simulation_end * 1.01):
                return dict(time=time, **{name: data[:, index+1] for index, name in enumerate(names)
                                          if name.endswith('_spatialMean')})
        raise ValueError(f'Cannot determine wall-probe precision or timestamps: {path}')
    raise FileNotFoundError(f'No nonempty wall-model probe in {directory}')


def final_precursor_profile(directory, options):
    """Read the final accumulated mean and RMS horizontal fluctuations in m/s."""
    groups = probe_series(directory, 'mean')
    if not groups:
        raise FileNotFoundError(f'No mean planar probes in {directory}')
    step = max(groups)
    if step <= options.timesteps[0]:
        raise ValueError('Final planar output precedes temporal averaging; run beyond its start')
    names = ('vx', 'vy', 'vz', 'vxvx', 'vyvy', 'vzvz')
    table = read_planar_profile(groups[step], [name + '_spatioTemporalMean' for name in names])
    if (len(table) < 2 or not np.isfinite(table).all() or np.any(np.diff(table[:, 0]) <= 0)
            or np.any(table[:, 4:] < -1e-7)):
        raise ValueError(f'Invalid accumulated planar profile at timestep {step}')
    # VF stores time averages of spatial covariances, already centered and kinematic.
    return dict(time=step*options.timestep, height=table[:, 0], velocity=table[:, 1:4],
                standard_deviation=np.sqrt(np.maximum(table[:, 4:], 0)))


def plane_snapshot(pieces, normal_axis, quantity='vx'):
    """Project each native level's centered thin slab, retaining levels for overlay."""
    axes = (1, 2) if normal_axis == 0 else (0, 2)
    levels = defaultdict(list)
    for path in pieces:
        levels[parse_binary_file_name(Path(path).name)['level']].append(path)
    layers = []
    for level, paths in sorted(levels.items()):
        points, values = [], []
        for path in paths:
            probe = pv.read(path)
            points.append(np.array(probe.points))
            values.append(np.array(probe.point_data[quantity]))
        points, values = np.concatenate(points), np.concatenate(values)
        coordinate, height, field, _ = to_structured_grid(points[:, axes[0]], points[:, axes[1]], values)
        layers.append((coordinate, height, field))
    return layers


def read_planar_profile(source, quantities):
    """Read named planar statistics, retaining finer-level values at overlapping heights."""
    import pyvista as pv

    sources = [Path(source)] if isinstance(source, (str, Path)) else list(map(Path, source))
    sources.sort(key=lambda path: int(path.name.split('_lev_')[1].split('_')[0]) if '_lev_' in path.name else 0)
    table = np.empty((0, len(quantities)+1))
    for path in sources:
        probe = pv.read(path)
        heights = np.array(probe.points)[:, 2]
        values = [np.array(probe.point_data[name]) for name in quantities]
        if not len(heights):
            continue
        table = table[(table[:, 0] < heights.min()) | (table[:, 0] > heights.max())]
        table = np.vstack([table, np.column_stack([heights, *values])])
    table = table[np.argsort(table[:, 0])]
    return table
