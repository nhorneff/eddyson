"""VirtualFluids initialization-cell sections and saved actuator nodes."""
from pathlib import Path
import re
import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.plot.mesh.plot import section_segments, subsample_grid_lines, plot_section


def load_data(directory, snapshot=None, turbine_id=0, prefix='hawc2'):
    directory = Path(directory)
    snapshots = {int(path.name.split('_t_')[-1].split('.')[0]): path
                 for path in directory.glob(f'ALM_ID_{turbine_id}_t_*.bin.vtu')}
    if not snapshots:
        raise FileNotFoundError(f'No actuator snapshots in {directory}')
    snapshot = min(snapshots) if snapshot is None else snapshot
    if snapshot not in snapshots:
        raise FileNotFoundError(f"Actuator snapshot {snapshot} is missing in {directory}")
    actuator = pv.read(snapshots[snapshot])
    hubs = np.asarray(actuator['Hub']).astype(bool)
    blades = np.asarray(actuator['Blade']) > 0
    if hubs.sum() != 1 or not blades.any():
        raise ValueError('Expected one hub and blade nodes')
    pattern = re.compile(rf'{re.escape(prefix)}_bin_lev_(\d+)_ID_\d+_Part_\d+_t_0\.vtk\.bin\.vtu$')
    files = [(int(match.group(1)), path) for path in sorted(directory.glob(f'{prefix}_bin_lev_*_t_0.vtk.bin.vtu'))
             if (match := pattern.fullmatch(path.name))]
    if not any(level == 0 for level, _ in files):
        raise FileNotFoundError(f'No level-0 initialization grid in {directory}')
    return dict(files=files, hub=np.asarray(actuator.points[hubs][0], dtype=float),
                nodes=np.asarray(actuator.points[blades], dtype=float),
                snapshot=snapshot)


def postprocess_data(data, settings):
    levels = {}
    x_plane = data['hub'][0] + settings.mesh_plane_x_D * settings.geometry_diameter
    for level, path in data['files']:
        reader = pv.get_reader(path)
        reader.disable_all_point_arrays()
        reader.disable_all_cell_arrays()
        mesh = reader.read()
        segments = section_segments(mesh, x_plane)
        if len(segments):
            levels.setdefault(level, []).append(segments)
    if not levels:
        raise ValueError('No VF cells intersect the requested section')
    sections = []
    for level, pieces in sorted(levels.items()):
        segments = np.concatenate(pieces)
        segments.sort(axis=1)
        segments = np.unique(segments, axis=0)
        segments = subsample_grid_lines(segments, settings.mesh_stride)
        sections.append((segments - data['hub'][1:]) / settings.geometry_diameter)
        print(f'VF mesh level {level}: {len(segments):,} displayed section edges', flush=True)
    # Restart the stride at each blade root; do not stride across blade boundaries.
    # VF's Blade array is a boolean mask; storage is three consecutive blades.
    nodes = np.concatenate([blade[::settings.mesh_stride]
                            for blade in np.split(data['nodes'], 3)])
    return dict(segments=sections, nodes=(nodes[:, 1:] - data['hub'][1:]) / settings.geometry_diameter)


def plot_data(ax, data, settings):
    plot_section(ax, data, settings)
