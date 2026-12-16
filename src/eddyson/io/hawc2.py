"""Persistent standalone reference paths and HAWC2 result readers."""

from pathlib import Path
from reference_repos.eddyson.src.eddyson.io.paths import output_directory
import re

import numpy as np
from wetb.gtsdf import gtsdf
from wetb.hawc2.Hawc2io import ReadHawc2


def time_series_path(stem):
    """Find HDF5 or legacy SEL results from their shared filename stem."""
    hdf5 = stem.with_suffix(".hdf5")
    return hdf5 if hdf5.is_file() else stem.with_suffix(".sel")


def load_hawc2_time_series_channels(result_path, channel_indices):
    """Keep original channel indices for the shared HAWC2 plot definitions."""
    channel_indices = sorted({0, *channel_indices})
    if result_path.suffix == ".hdf5":
        time, values, info = gtsdf.load(str(result_path))
        data_subset = np.column_stack([
            time if channel == 0 else values[:, channel - 1]
            for channel in channel_indices
        ])
        channel_info = [
            ["Time"] + list(info["attribute_names"]),
            ["s"] + list(info["attribute_units"]),
            ["Time"] + list(info["attribute_descriptions"]),
        ]
    else:
        reader = ReadHawc2(str(result_path), ReadOnly=1)
        data_subset = reader.ReadAll(channel_indices)
        channel_info = reader.ChInfo
    # Some coupled .sel files keep the original scan count even when the .dat file is shorter.
    data = np.full((data_subset.shape[0], max(channel_indices) + 1), np.nan)
    for column_index, channel_index in enumerate(channel_indices):
        data[:, channel_index] = data_subset[:, column_index]
    info = {
        "attribute_names": channel_info[0][: data.shape[1]],
        "attribute_units": channel_info[1][: data.shape[1]],
        "attribute_descriptions": channel_info[2][: data.shape[1]],
    }
    return data[:, 0], data, info


def read_radial_output_time(radial_path):
    """Read the snapshot time recorded in a HAWC2 radial-output header."""
    with radial_path.open() as radial_file:
        for line in radial_file:
            if "Radial output at time:" in line:
                return float(line.rsplit(":", maxsplit=1)[1])
    raise ValueError(f"Could not find the radial output time in {radial_path}")


def load_radial_moment_snapshot(result_path, *, allow_missing=False):
    """Final blade-1 structural moments from tagged spanwise HTC sensors, in MN m.

    Each forcemomentvec_interp sensor emits Fx/Fy/Fz [kN], then Mx/My/Mz
    [kNm]. Its comment must include radial_moment_r=<root-relative radius>.
    allow_missing returns None only when no tagged moment channels exist.
    """
    result_path = Path(result_path)
    if result_path.suffix == ".hdf5":
        _, values, info = gtsdf.load(str(result_path))
        channels = [(i, unit.strip(), description) for i, (unit, description) in enumerate(
            zip(info["attribute_units"], info["attribute_descriptions"]))]
    else:
        channels = []
        for line in result_path.read_text().replace("\x00", "").splitlines():
            if "radial_moment_r=" in line and "kNm" in line:
                channels.append((int(line.split()[0]) - 1, "kNm", line))
    stations = {}
    for column, unit, description in channels:
        match = re.search(r"radial_moment_r=([-+0-9.eE]+)", description)
        if match and unit == "kNm":
            stations.setdefault(float(match[1]), []).append(column)
    if not stations and allow_missing:
        return None
    if len(stations) < 2 or any(len(columns) != 3 for columns in stations.values()):
        raise ValueError(f"{result_path}: missing spanwise moment sensors. Copy the tagged "
                         "forcemomentvec_interp sensors with solvers.hawc2.setup.add_radial_moment_output in the run's "
                         "output block and rerun; retain these channels in DAT/SEL exports.")
    radius = np.array(sorted(stations))
    columns = [column for r in radius for column in sorted(stations[r])]
    if result_path.suffix == ".hdf5":
        moments = values[-1, columns]
    else:
        moments = ReadHawc2(str(result_path), ReadOnly=1).ReadAll(columns)[-1]
    return radius, moments.reshape(-1, 3) / 1000


def load_azimuthal_channels(path):
    """Locate the explicitly appended seven-channel blade-1 sensor block."""
    if path.suffix == '.hdf5':
        time, values, info = gtsdf.load(str(path))
        names, descriptions = info['attribute_names'], info['attribute_descriptions']
    else:
        reader = ReadHawc2(str(path), ReadOnly=1)
        data = reader.ReadAll()
        time, values = data[:, 0], data[:, 1:]
        names, descriptions = reader.ChInfo[0][1:], reader.ChInfo[2][1:]
    candidates = [i for i, name in enumerate(names) if str(name).lower().strip().startswith('azi')]
    for index in reversed(candidates):
        block = [str(name).lower() for name in names[index:index + 7]]
        blade_one = re.search(r'blade\s+1\b', str(descriptions[index]), re.IGNORECASE)
        if blade_one and len(block) == 7 and all(token in name for token, name in zip(
                ('azi', 'alfa', 'vrel', 'cl', 'cd', 'secfrc', 'secfrc'), block)):
            if 'fy' not in block[5] or 'fx' not in block[6] or not all('r.coo' in name for name in block[5:]):
                continue
            return time, values[:, index], values[:, index + 1:index + 7], descriptions[index:index + 7]
    raise ValueError(f'{path}: missing blade-1 azimuthal sensor block; rerun with the updated runner')


def load_blade_tip_deflections(path):
    """Blade-1 elastic Dx/Dy/Rz at the tip, in m/m/deg, and measured azimuth.

    Select native elastic states in blade coordinates, excluding rigid motion,
    pitch and undeformed prebend. Metadata selection tolerates appended sensors.
    """
    path = Path(path)
    if path.suffix == '.hdf5':
        time, values, info = gtsdf.load(str(path))
        names, units, descriptions = (info[key] for key in (
            'attribute_names', 'attribute_units', 'attribute_descriptions'))
    else:
        reader = ReadHawc2(str(path), ReadOnly=1)
        data = reader.ReadAll()
        time, values = data[:, 0], data[:, 1:]
        names, units, descriptions = [items[1:] for items in reader.ChInfo]
    descriptions = [' '.join(str(item).lower().split()) for item in descriptions]
    azimuth = [i for i, description in enumerate(descriptions)
               if description == 'azimuth of blade 1' and str(units[i]).strip() == 'deg']
    if len(azimuth) != 1:
        raise ValueError(f'{path}: expected one blade-1 azimuth channel in degrees')
    columns, stations = [], []
    for component, quantity, unit in (('Dx', 'deflection', 'm'), ('Dy', 'deflection', 'm'),
                                       ('Rz', 'rotation', 'deg')):
        candidates = [i for i, description in enumerate(descriptions)
                      if description.startswith(f'elastic {quantity} blade1 {component.lower()} ')
                      and 'mbdy:blade1' in description and 'coo: blade1' in description
                      and 'center:c2def' in description
                      and re.search(r's/S=\s*1\.00\b', description, re.IGNORECASE)
                      and str(names[i]).split()[0] == component and str(units[i]).strip() == unit]
        if not candidates:
            raise ValueError(f'{path}: missing native elastic blade-1 tip {component} [{unit}]; '
                             'rerun with elastic tip output enabled')
        # The dedicated tip sensor precedes optional per-node sensor blocks.
        columns.append(candidates[0])
        station = re.search(r'\bs=\s*([-+0-9.e]+)\[m\]', descriptions[candidates[0]])
        if station is None:
            raise ValueError(f'{path}: missing tip span coordinate')
        stations.append(float(station[1]))
    if not np.allclose(stations, stations[0], rtol=0, atol=0.01):
        raise ValueError(f'{path}: tip deflections do not share the same span position: {stations}')
    return time, values[:, azimuth[0]], values[:, columns], stations[0]


def load_coupled_hawc2_history(run_path, turbine_id=0):
    """Read one turbine's native history with channel metadata and no time column."""
    files = sorted(output_directory(run_path, 'hawc2').glob(f'*_wt{turbine_id}.hdf5'))
    if not files:
        files = sorted(output_directory(run_path, 'hawc2').glob(f'*_wt{turbine_id}.sel'))
    if len(files) != 1:
        raise ValueError(f'Expected one HAWC2 time series for turbine {turbine_id}, found {files}')
    return load_hawc2_history(files[0])


def load_hawc2_history(result_path):
    """Read an explicit native HDF5 or SEL result, preserving channel metadata."""
    result_path = Path(result_path)
    if result_path.suffix == '.hdf5':
        return gtsdf.load(str(result_path))
    reader = ReadHawc2(str(result_path), ReadOnly=1)
    data = reader.ReadAll()
    return data[:, 0], data[:, 1:], dict(attribute_names=reader.ChInfo[0][1:],
                                       attribute_units=reader.ChInfo[1][1:],
                                       attribute_descriptions=reader.ChInfo[2][1:])


def load_radial_deflections(result_path, target_time, blade=1):
    """Native elastic flapwise Dy, edgewise Dx and torsional Rz in m/m/deg.

    Span coordinates and units come from the sensors, excluding rigid motion,
    pitch and prebend. Repeated tip sensors use the first recorded channel.
    """
    reader = ReadHawc2(str(result_path), ReadOnly=1)
    stations = {}
    pattern = (rf'elastic (?:Deflection|Rotation) blade{blade} (Dy|Dx|Rz) '
               rf'Mbdy:blade{blade} s=\s*([-+0-9.eE]+)\[m\].*'
               rf'coo: blade{blade} center:c2def')
    for column, description in enumerate(reader.ChInfo[2]):
        match = re.match(pattern, description)
        if match:
            component, span = match.groups()
            stations.setdefault(float(span), {}).setdefault(component, column)
    span, channels = zip(*sorted(stations.items()))
    columns = [[station[component] for component in ('Dy', 'Dx', 'Rz')] for station in channels]
    data = reader.ReadAll()
    sample = np.abs(data[:, 0] - target_time).argmin()
    scales = [[{'m': 1, 'deg': 1, 'rad': 180 / np.pi}[reader.ChInfo[1][column].strip()]
               for column in station] for station in columns]
    return np.array(span), data[sample, columns] * scales


def mean_rotor_load(result_path, window, quantity):
    """Time-weighted aerodynamic rotor thrust/power in MN/MW over the final window."""
    from reference_repos.eddyson.src.eddyson.flow.statistics import time_window_means

    name, units = {
        'thrust': ('Aero rotor thrust', {'N': 1e-6, 'kN': 1e-3, 'MN': 1}),
        'power': ('Aero rotor power', {'W': 1e-6, 'kW': 1e-3, 'MW': 1}),
    }[quantity]
    reader = ReadHawc2(str(result_path), ReadOnly=1)
    descriptions = [description.strip() for description in reader.ChInfo[2]]
    column = descriptions.index(name)
    factor = units[reader.ChInfo[1][column].strip()]
    data = (reader.ReadAll()[:, [0, column]] if reader.FileFormat == 'GTSDF'
            else reader.ReadAll([0, column]))
    time, values = data[:, 0], data[:, 1] * factor
    mean = time_window_means(time, values, window)[0][-1]
    return float(mean), (float(time[-1] - window), float(time[-1]))


def mean_rotor_thrust(result_path, window):
    return mean_rotor_load(result_path, window, 'thrust')


def mean_rotor_power(result_path, window):
    return mean_rotor_load(result_path, window, 'power')
