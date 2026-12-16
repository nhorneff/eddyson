"""Sample saved upstream planes and read turbine operating histories."""

from reference_repos.eddyson.src.eddyson.io.json import read_json
from pathlib import Path
from wetb.hawc2.htc_file import HTCFile
from wetb.hawc2.shear_file import ShearFile
from reference_repos.eddyson.src.eddyson.io.paths import input_file, standalone_input
from reference_repos.eddyson.src.eddyson.flow.inflow import inlet_schedule
import numpy as np
import pyvista as pv
from scipy.interpolate import RegularGridInterpolator
from . import virtualfluids as vf
from .precursor import probe_series
from .hawc2 import gtsdf, ReadHawc2

def upstream_probe_profiles(directory, hub, diameter, distances, heights, timestep, *, start=None, end=None):
    """Sample vertical streamwise profiles from saved y-plane probe slabs.

    Average across each slab's saved y coordinates (not an exact hub-y line).
    Interpolate x/z within cells and prefer finite samples from the finest level.
    Never extrapolate beyond saved probes. Use instantaneous vx, not cumulative means.
    """
    directory = Path(directory)
    hub, heights, distances = map(lambda x: np.asarray(x, dtype=float), (hub, heights, distances))
    if (hub.shape != (3,) or heights.ndim != 1 or distances.ndim != 1 or not len(distances)
            or not all(np.isfinite(x).all() for x in (hub, heights, distances))
            or diameter <= 0 or timestep <= 0 or np.any(distances <= 0)):
        raise ValueError('Use finite coordinates, positive diameter/timestep and positive upstream distances')
    groups = probe_series(directory / 'planes' if (directory / 'planes').is_dir() else directory, 'y_plane')
    selected = [(step, paths) for step, paths in groups.items()
                if (start is None or step*timestep >= start) and (end is None or step*timestep <= end)]
    if len(selected) < 2:
        raise ValueError('Need at least two saved y-plane snapshots in the requested averaging interval')
    x = hub[0] - distances * diameter
    points = np.column_stack((np.repeat(x, len(heights)), np.tile(heights, len(x))))
    samples, y_ranges = [], []
    for step, paths in selected:
        levels = {}
        for path in paths:
            levels.setdefault(vf.parse_binary_file_name(path.name)['level'], []).append(path)
        values = np.full(len(points), np.nan)
        y_range = [np.inf, -np.inf]
        for level, pieces in sorted(levels.items()):
            coordinates, velocities = [], []
            for path in pieces:
                probe = pv.read(path)
                coordinates.append(np.array(probe.points))
                velocities.append(vf.get_point_array(probe, 'vx'))
            coordinates = np.concatenate(coordinates)
            axis_x, axis_z, field, counts = vf.to_structured_grid(
                coordinates[:, 0], coordinates[:, 2], np.concatenate(velocities))
            if len(axis_x) < 2 or len(axis_z) < 2:
                continue
            field[counts == 0] = np.nan
            sampled = RegularGridInterpolator((axis_x, axis_z), field, bounds_error=False, fill_value=np.nan)(points)
            valid = np.isfinite(sampled)
            if valid.any():
                values[valid] = sampled[valid]
                # Record the slab extent of every contributing level.
                y_range = [min(y_range[0], coordinates[:, 1].min()), max(y_range[1], coordinates[:, 1].max())]
        if not np.isfinite(values).all():
            missing = np.unique(np.repeat(distances, len(heights))[~np.isfinite(values)])
            raise ValueError(f'VF probes do not cover the requested heights/distances {missing.tolist()} D '
                             f'at timestep {step}; extend the recorded probes instead of extrapolating')
        samples.append(values.reshape(len(x), len(heights)))
        y_ranges.append(y_range)
    time = np.array([step * timestep for step, paths in selected])
    samples = np.asarray(samples)
    # Trapezoidal time weights accommodate irregular output times without bias.
    from reference_repos.eddyson.src.eddyson.flow.statistics import time_weights
    weights = time_weights(time)
    mean = np.einsum('t,tdz->dz', weights, samples)
    std = np.sqrt(np.einsum('t,tdz->dz', weights, (samples - mean)**2))
    return dict(time=time, heights=heights, distances=distances, velocity=samples, mean=mean, std=std,
                slab_y_range=np.array([np.min(y_ranges, axis=0)[0], np.max(y_ranges, axis=0)[1]]), weights=weights)

def operating_history(path):
    """Native speed, blade-1 pitch, aero power and thrust in rpm/deg/MW/MN."""
    path = Path(path)
    if path.suffix == '.hdf5':
        time, values, info = gtsdf.load(str(path))
        descriptions, units = info['attribute_descriptions'], info['attribute_units']
    else:
        reader = ReadHawc2(str(path), ReadOnly=1)
        data = reader.ReadAll()
        time, values = data[:, 0], data[:, 1:]
        descriptions, units = reader.ChInfo[2][1:], reader.ChInfo[1][1:]
    descriptions = [' '.join(str(value).lower().split()) for value in descriptions]
    columns = []
    for description, unit, factor in (('rotor speed', 'rad/s', 30/np.pi), ('pitch1 angle', 'rad', 180/np.pi),
                                       ('aero rotor power', 'kW', .001), ('aero rotor thrust', 'kN', .001)):
        matches = [i for i, item in enumerate(descriptions) if item == description and str(units[i]).strip() == unit]
        if len(matches) != 1:
            raise ValueError(f'{path}: expected one {description} channel in {unit}')
        columns.append(values[:, matches[0]] * factor)
    return time, np.column_stack(columns)


def recorded_wind_profiles(run_path, standalone, heights, times, model_path):
    """Evaluate actual saved inlet/HTC schedules at common absolute VF heights.

    HAWC2 is a prescribed free-wind profile, not its induced rotor velocity.
    VF here is its prescribed inlet; local CFD velocities are sampled separately.
    """
    from reference_repos.eddyson.src.eddyson.config.yaml import read_yaml, find_value
    run_path, standalone = Path(run_path), Path(standalone)
    config = read_yaml(input_file(run_path, 'input.yaml').read_text())
    placement = read_json(input_file(run_path, 'turbine_placement.json'))
    origin = float(placement['tower_base_positions'][0][2]) - float(find_value(config, 'hawc_origin_to_tower_base_vf_z'))
    inlet_path = input_file(run_path, 'generated_velocity_inlet/velocity_inlet.json')
    if not inlet_path.is_file():
        inlet_path = run_path / 'virtualfluids_output/generated_velocity_inlet/velocity_inlet.json'
    metadata = read_json(inlet_path)
    schedule = inlet_schedule(**{key: value for key, value in metadata.items() if key in inlet_schedule.__dataclass_fields__})
    heights, times = np.asarray(heights, dtype=float), np.asarray(times, dtype=float)
    if schedule.profile_heights is not None:
        profile = np.interp(heights, schedule.profile_heights, schedule.profile_speeds)
    elif schedule.linear_gradient is not None:
        profile = schedule.target + schedule.linear_gradient * (heights - schedule.reference_height)
    elif schedule.roughness is not None:
        profile = schedule.friction_velocity / .4 * np.log1p(np.maximum(heights, 0) / schedule.roughness)
    else:
        profile = np.full_like(heights, schedule.target)
    vf_prescribed = schedule.speed(times)[:, None] / schedule.target * profile
    htc = HTCFile(str(standalone_input(standalone, 'input.htc')), modelpath=str(model_path))
    if (int(htc.wind.shear_format[0]) != 0 or 'user_defined_shear' not in htc.wind
            or int(htc.wind.turb_format[0]) != 0):
        raise ValueError('Expected the recorded laminar HAWC2 custom shear table')
    shear = ShearFile.load(str(standalone_input(standalone, 'inflow_shear.dat')))
    if np.any(heights - origin < shear.w_positions[0]) or np.any(heights - origin > shear.w_positions[-1]):
        raise ValueError('Requested heights lie outside the saved HAWC2 shear table')
    wind = np.full_like(times, float(htc.wind.wsp[0]))
    for line in htc.wind:
        kind = line.name_.split('__')[0]
        if kind == 'wind_ramp_factor':
            raise ValueError('Multiplicative HAWC2 wind ramps are not supported by this comparison')
        if kind == 'wind_ramp_abs':
            start, stop, component, increment = map(float, line.values)
            if component != 0 or stop <= start:
                raise ValueError('Expected increasing streamwise HAWC2 wind_ramp_abs segments')
            wind += increment * np.clip((times - start) / (stop - start), 0, 1)
    shape = shear.uvw(np.zeros_like(heights), heights - origin, u0=1)[0]
    return vf_prescribed, wind[:, None] * shape, origin
