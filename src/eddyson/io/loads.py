"""Native HAWC2 load, radial, torsion, and deflection samples."""
from pathlib import Path
import re
import numpy as np
from wetb.hawc2.Hawc2io import ReadHawc2
from wetb.hawc2.at_time_file import AtTimeFile

def last_ascii_row(path, columns):
    """Read the actual last row, even if the SEL's scan count is stale."""
    with Path(path).open('rb') as stream:
        position = stream.seek(0, 2)
        tail = b''
        while position:
            count = min(position, 8192)
            position -= count
            stream.seek(position)
            tail = stream.read(count) + tail
            lines = tail.splitlines()
            # A partial first line must not be mistaken for a complete sample.
            for line in reversed(lines if position == 0 else lines[1:]):
                if not line.strip() or line.lstrip().startswith(b'#'):
                    continue
                values = np.fromstring(line.decode().replace('D', 'E'), sep=' ')
                if len(values) != columns:
                    raise ValueError(f'Incomplete last sample in {path}: expected {columns} columns, got {len(values)}')
                return values
    raise ValueError(f'No samples in {path}')

def final_rotor_loads(path):
    """Return time in seconds, aerodynamic power in kW, and thrust in kN."""
    reader = ReadHawc2(str(path), ReadOnly=1)
    channels = []
    for description in ('Aero rotor power', 'Aero rotor thrust'):
        matches = [i for i, name in enumerate(reader.ChInfo[2])
                   if name.strip().casefold() == description.casefold()]
        if len(matches) != 1:
            raise ValueError(f'Expected one {description!r} channel in {path}, found {len(matches)}')
        channels.append(matches[0])
    if reader.FileFormat == 'HAWC2_ASCII':
        row = last_ascii_row(Path(path).with_suffix('.dat'), len(reader.ChInfo[0]))
        values = row[[0, *channels]]
    else:
        # WETB ignores the requested channels for GTSDF and returns every column.
        data = (reader.ReadAll()[:, [0, *channels]] if reader.FileFormat == "GTSDF"
                else reader.ReadAll([0, *channels]))
        if len(data) == 0:
            raise ValueError(f'No samples in {path}')
        values = data[-1]
    factors = ({'w': 0.001, 'kw': 1.0, 'mw': 1000.0}, {'n': 0.001, 'kn': 1.0, 'mn': 1000.0})
    result = [float(values[0])]
    for channel, value, units in zip(channels, values[1:], factors):
        unit = reader.ChInfo[1][channel].strip().lower()
        if unit not in units:
            raise ValueError(f'Unsupported load unit {unit!r} in {path}')
        result.append(float(value) * units[unit])
    if not np.all(np.isfinite(result)):
        raise ValueError(f'Nonfinite final load sample in {path}')
    return tuple(result)

def radial_output_time(path):
    with Path(path).open() as stream:
        for _ in range(10):
            line = stream.readline()
            match = re.search(r'Radial output at time:\s*([-+\d.eEdD]+)', line)
            if match:
                return float(match[1].replace('D', 'E'))
    raise ValueError(f'No radial-output timestamp in {path}')

def sectional_forces(path):
    at_time = AtTimeFile(path)
    try:
        data = np.array([at_time.radius_curved_ac(), at_time.secfrc_rpx(), at_time.secfrc_rpy()]).T
    except AttributeError as error:
        raise ValueError(f'Missing rotor-plane sectional-force channels in {path}') from error
    if len(data) == 0 or not np.all(np.isfinite(data)):
        raise ValueError(f'Invalid sectional-force samples in {path}')
    return radial_output_time(path), data

def find_load_files(directory, turbine_index=0):
    directory = Path(directory)
    candidates = sorted(directory.glob(f'*_wt{turbine_index}.sel'))
    if not candidates:
        candidates = sorted(directory.glob(f'*_wt{turbine_index}.hdf5'))
    if len(candidates) != 1:
        raise ValueError(f'Expected one time-series result for turbine {turbine_index} in {directory}; found {len(candidates)}')
    radial = []
    for path in directory.glob(f'*_wt{turbine_index}.dat'):
        with path.open() as stream:
            header = ''.join(stream.readline() for _ in range(10)).lower()
        if 'secfrc_rpx' in header and 'secfrc_rpy' in header:
            radial.append((radial_output_time(path), path))
    if not radial:
        raise ValueError(f'No sectional-force snapshot for turbine {turbine_index} in {directory}')
    return candidates[0], max(radial, key=lambda item: (item[0], item[1].name))[1]

def torsion_snapshot(path, target_time):
    """Blade-1 elastic torsion [deg] nearest the radial snapshot time."""
    reader = ReadHawc2(str(path), ReadOnly=1)
    channels, radii, factors = [], [], []
    for channel, description in enumerate(reader.ChInfo[2]):
        match = re.search(r'Aero elastic torsion of blade\s+1 at radius\s+([-+\d.eEdD]+)', description)
        if match:
            unit = reader.ChInfo[1][channel].strip().lower()
            if unit not in ('deg', 'rad'):
                raise ValueError(f'Unsupported torsion unit {unit!r} in {path}')
            channels.append(channel)
            radii.append(float(match[1].replace('D', 'E')))
            factors.append(180 / np.pi if unit == 'rad' else 1)
    if not channels:
        raise ValueError(f'No blade-1 elastic torsion channels in {path}')
    if not np.isfinite(target_time):
        raise ValueError(f'Invalid torsion target time for {path}')
    if reader.FileFormat == 'HAWC2_ASCII':
        closest, distance = None, np.inf
        with Path(path).with_suffix('.dat').open() as stream:
            for line in stream:
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                time = float(line.split(maxsplit=1)[0].replace('D', 'E'))
                if not np.isfinite(time):
                    raise ValueError(f'Nonfinite sample time in {path}')
                delta = abs(time - target_time)
                if delta <= distance:
                    closest, distance = line, delta
                elif time > target_time:
                    break
        if closest is None:
            raise ValueError(f'No torsion samples in {path}')
        row = np.fromstring(closest.replace('D', 'E'), sep=' ')
        if len(row) != len(reader.ChInfo[0]):
            raise ValueError(f'Incomplete torsion sample in {path}')
        sample = row[[0, *channels]]
    else:
        # WETB ignores the requested channels for GTSDF and returns every column.
        data = (reader.ReadAll()[:, [0, *channels]] if reader.FileFormat == "GTSDF"
                else reader.ReadAll([0, *channels]))
        if len(data) == 0 or not np.all(np.isfinite(data[:, 0])):
            raise ValueError(f'Invalid torsion samples in {path}')
        distances = abs(data[:, 0] - target_time)
        # Match the ASCII reader: prefer the later sample in an equal-distance tie.
        sample = data[np.flatnonzero(distances == distances.min())[-1]]
    torsion = sample[1:] * factors
    if not np.all(np.isfinite([*radii, *sample])):
        raise ValueError(f'Nonfinite torsion sample in {path}')
    unique, inverse, counts = np.unique(radii, return_inverse=True, return_counts=True)
    averaged = np.bincount(inverse, weights=torsion) / counts
    return float(sample[0]), np.column_stack((unique, averaged))

def flapwise_snapshot(path, rigid_path):
    """Rotor-plane-y displacement from rigid C3.1 positions, in metres."""
    at_time, rigid = AtTimeFile(path), AtTimeFile(rigid_path)
    try:
        radius = np.asarray(at_time.radius_curved_ac())
        position = np.asarray(getattr(at_time, 'pos_rp y')())
        rigid_radius = np.asarray(rigid.radius_curved_ac())
        rigid_position = np.asarray(getattr(rigid, 'pos_rp y')())
    except AttributeError as error:
        raise ValueError(f'Missing rotor-plane-y position channels in {path} or {rigid_path}') from error
    if (len(radius) == 0 or len(rigid_radius) == 0 or
            not all(np.all(np.isfinite(v)) for v in (radius, position, rigid_radius, rigid_position)) or
            np.any(np.diff(rigid_radius) <= 0)):
        raise ValueError(f'Invalid flapwise position samples in {path} or {rigid_path}')
    displacement = position - np.interp(radius, rigid_radius, rigid_position)
    return radial_output_time(path), np.column_stack((radius, displacement))
