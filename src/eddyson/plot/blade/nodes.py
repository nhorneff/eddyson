"""Render saved blade-node chains without smoothing or geometric reconstruction."""

from reference_repos.eddyson.src.eddyson.io.json import read_json
from pathlib import Path
from reference_repos.eddyson.src.eddyson.io.paths import input_file

import numpy as np


def draw_blade_nodes(ax, blades, *, hub, rotor_diameter, xlim_d, zlim_d,
                     colors, node_size, line_width):
    """Draw true node chains on an existing axes in the fixed side projection."""
    hub = np.asarray(hub, dtype=float)
    if hub.shape != (3,) or not np.isfinite(hub).all():
        raise ValueError('hub must contain three finite coordinates')
    if not np.isfinite(rotor_diameter) or rotor_diameter <= 0:
        raise ValueError('rotor_diameter must be positive and finite')
    if len(blades) != 3:
        raise ValueError('Expected three root-to-tip blade-node chains')
    for index, blade in enumerate(blades):
        points = np.asarray(blade, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError('Each blade must contain at least two finite XYZ nodes')
        points = (points - hub) / rotor_diameter
        ax.plot(points[:, 0], points[:, 2], '-o', color=colors[index],
                markersize=node_size, linewidth=line_width, label=f'Blade {index + 1}')
    # Same camera as Q: look along +y, with +x right and +z up.
    ax.set(xlim=xlim_d, ylim=zlim_d, xlabel='x/D from hub', ylabel='z/D from hub',
           title='Structural nodes')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='upper right')


def plot_blade_snapshot(blades, output_file, *, hub, time,
                        rotor_diameter, xlim_d, zlim_d, colors, node_size, line_width):
    """Plot ordered XYZ nodes in the Q animation's orthographic side view.

    Each blade is one root-to-tip array. Lines connect only adjacent saved nodes;
    there is no interpolation, deformation exaggeration, or connection across blades.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        draw_blade_nodes(ax, blades, hub=hub, rotor_diameter=rotor_diameter,
                         xlim_d=xlim_d, zlim_d=zlim_d, colors=colors,
                         node_size=node_size, line_width=line_width)
        ax.set_title(f'Structural nodes, t = {time:.3f} s')
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file


def load_structural_node_history(run_path, turbine_id=0, *, include_moments=False):
    """Read saved global position channels and translate them into VF coordinates."""
    import json
    import re
    from reference_repos.eddyson.src.eddyson.io.hawc2 import load_coupled_hawc2_history
    from reference_repos.eddyson.src.eddyson.config.yaml import read_yaml, find_value

    run_path = Path(run_path)
    inputs = input_file(run_path, 'turbine_placement.json').parent
    metadata_path = inputs / 'structural_node_output.json'
    if not metadata_path.is_file():
        raise FileNotFoundError('Structural-node output is missing. Rerun with write_blade_structural_nodes = true.')
    addresses = read_json(metadata_path)
    time, values, info = load_coupled_hawc2_history(run_path, turbine_id)
    descriptions = info['attribute_descriptions']
    units = info.get('attribute_units', [''] * len(descriptions))
    pattern = re.compile(r'State pos ([xyz])\s+Mbdy:(blade[123])\s+E-nr:\s*(\d+)\s+Z-rel:\s*([\d.]+)\s+coo:\s*global', re.I)
    channels = {}
    for column, description in enumerate(descriptions):
        match = pattern.search(str(description))
        if match:
            axis, blade, element, relative = match.groups()
            channels.setdefault((blade.lower(), int(element), float(relative), axis.lower()), column)
    blades = []
    for name in ('blade1', 'blade2', 'blade3'):
        try:
            indices = [[channels[(name, element, relative, axis)] for axis in 'xyz']
                       for element, relative in addresses[name]]
        except KeyError as error:
            raise ValueError(f'Missing structural position channel {error.args[0]}; rerun with node output enabled') from error
        xyz = values[:, np.asarray(indices)]
        # Same HAWC2 global -> VF mapping as hawc2gl_to_uvw: (y, x, -z).
        xyz = xyz[:, :, [1, 0, 2]].copy()
        xyz[:, :, 2] *= -1
        blades.append(xyz)
    placement = read_json(inputs / 'turbine_placement.json')
    config_path = input_file(run_path, 'input.yaml')
    if config_path.is_file():
        config = {f"hawc_origin_to_tower_base_vf_{axis}": find_value(read_yaml(config_path.read_text()), f"hawc_origin_to_tower_base_vf_{axis}") for axis in "xyz"}
    else:
        # Older recorded runs archived the same placement values as key=value.
        config = dict(re.findall(r'^\s*(hawc_origin_to_tower_base_vf_[xyz])\s*=\s*([-+\d.eE]+)',
                                 (inputs / 'config.cfg').read_text(), flags=re.M))
    offset = np.array([float(config[f'hawc_origin_to_tower_base_vf_{axis}']) for axis in 'xyz'])
    translation = np.asarray(placement['tower_base_positions'][turbine_id]) - offset
    blades = [xyz + translation for xyz in blades]
    if not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError('Structural output times must be finite and strictly increasing')
    if not all(np.isfinite(xyz).all() for xyz in blades):
        raise ValueError('Structural-node coordinates must be finite')
    result = time, blades, np.asarray(placement['rotor_centers'][turbine_id])
    if not include_moments:
        return result
    moments = []
    for name in ('blade1', 'blade2', 'blade3'):
        indices = []
        for node in range(len(addresses[name])):
            tag = re.compile(rf'structural_moment_{name}_node={node}(?!\d)')
            columns = [column for column, (description, unit) in enumerate(zip(descriptions, units))
                       if tag.search(str(description)) and str(unit).strip() == 'kNm']
            if not columns and 'moment_radii' in addresses:
                radius = addresses['moment_radii'][name][node]
                by_axis = {}
                pattern = re.compile(rf'Moment_intp\s+M([xyz])\s+Mbdy:{name}\s+s=\s*([-+\d.]+)'
                                     rf'\[m\].*coo:\s*{name}\s+center:c2def', re.I)
                for column, (description, unit) in enumerate(zip(descriptions, units)):
                    match = pattern.search(str(description))
                    if match and str(unit).strip() == 'kNm' and abs(float(match[2]) - radius) <= .0051:
                        by_axis.setdefault(match[1].lower(), []).append(column)
                if all(len(by_axis.get(axis, [])) == 1 for axis in 'xyz'):
                    columns = [by_axis[axis][0] for axis in 'xyz']
            # forcemomentvec_interp writes Mx, My, Mz in that order after Fx, Fy, Fz.
            if len(columns) != 3:
                raise ValueError(f'Missing structural moments for {name} node {node}; '
                                 'rerun with write_blade_structural_nodes = true using the updated sensors')
            indices.append(columns)
        moments.append(values[:, np.asarray(indices)] / 1000)  # kNm -> MN m
    if not all(np.isfinite(moment).all() for moment in moments):
        raise ValueError('Structural-node moments must be finite')
    return (*result, moments)


def physical_frame_durations(frame_times):
    """GIF delays from physical seconds, rounded cumulatively to 10 ms ticks.

    The final frame holds for the preceding interval; the loop reset is not a
    simulated continuation. Cumulative rounding avoids drift for fractional ticks.
    """
    times = np.asarray(frame_times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Provide at least two finite, strictly increasing frame times')
    boundaries = np.append(times, times[-1] + times[-1] - times[-2]) - times[0]
    durations = np.diff(np.rint(boundaries * 100).astype(np.int64)) * 10
    if np.any(durations < 20):
        raise ValueError('Increase animation stride: delays below 20 ms are not reliably played by GIF viewers')
    if np.any(durations > 655350):
        raise ValueError('Frame interval exceeds the GIF delay limit')
    return durations.tolist()


def assemble_blade_gif(frame_paths, output_file, duration_ms=None, *, frame_times=None):
    """Write frames incrementally so long structural histories do not fill RAM."""
    from PIL import Image, GifImagePlugin

    if frame_times is not None:
        if duration_ms is not None:
            raise ValueError('Specify physical frame times or a fixed delay, not both')
        durations = physical_frame_durations(frame_times)
    else:
        if duration_ms is None or not np.isfinite(duration_ms) or duration_ms < 10:
            raise ValueError('Provide physical frame times or a GIF delay of at least 10 ms')
        durations = [duration_ms] * len(frame_paths)
    if not frame_paths or len(durations) != len(frame_paths):
        raise ValueError('Provide one physical time for every frame')
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open('wb') as stream:
        size = None
        for index, path in enumerate(frame_paths):
            duration_ms = durations[index]
            with Image.open(path) as source:
                frame = source.convert('P', palette=Image.Palette.ADAPTIVE)
            try:
                if index == 0:
                    size = frame.size
                    header, _ = GifImagePlugin.getheader(frame, info={'loop': 0, 'duration': duration_ms})
                    stream.writelines(header)
                elif frame.size != size:
                    raise ValueError('All GIF frames must have the same size')
                stream.writelines(GifImagePlugin.getdata(
                    frame, duration=duration_ms, disposal=2, include_color_table=True))
            finally:
                frame.close()
        stream.write(b';')
    return output_file


def plot_blade_moment_snapshot(blades, moments, output_file, *, hub, time,
                               rotor_diameter, ylim_d, zlim_d, moment_limits,
                               cmap, node_size, line_width, line_color, show_root_values=False):
    """Front projection along VF x; local blade Mx/My/Mz color each saved node."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    fig, axes = plt.subplots(1, 3, layout='constrained')
    try:
        for component, (ax, label) in enumerate(zip(axes, ('Flapwise', 'Edgewise', 'Torsional'))):
            norm = Normalize(*moment_limits[component])
            for blade, moment in zip(blades, moments):
                points = (np.asarray(blade) - hub) / rotor_diameter
                ax.plot(points[:, 1], points[:, 2], color=line_color, linewidth=line_width, zorder=1)
                ax.scatter(points[:, 1], points[:, 2], c=moment[:, component], cmap=cmap,
                           norm=norm, s=node_size ** 2, edgecolors='none', zorder=2)
            if show_root_values:
                values = '   '.join(f'B{i + 1}: {moment[0, component]:.3f}'
                                    for i, moment in enumerate(moments))
                ax.text(.5, -.21, f'Root [MN m]   {values}', transform=ax.transAxes,
                        ha='center', va='top', fontsize='small')
            ax.set(xlim=ylim_d, ylim=zlim_d, xlabel='y/D from hub', ylabel='z/D from hub')
            ax.set_aspect('equal', adjustable='box')
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, location='top',
                         orientation='horizontal', label=f'{label} moment [MN m]')
        fig.suptitle(f'Structural moments, t = {time:.3f} s')
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file
