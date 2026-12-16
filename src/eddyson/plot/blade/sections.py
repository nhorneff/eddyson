"""Exact structural-node section crosses from native HAWC2 offset-point sensors.

HAWC2 state/state_at outputs use the same blade body as their output frame.
Subtracting each node from its two unit-offset probes gives the deformed local
FEM section x/y axes. No rotor-angle estimate, tangent fit or Euler reconstruction
is used. See HAWC2 manual, Output: mbdy state and state_at.
"""

from reference_repos.eddyson.src.eddyson.io.json import read_json
from pathlib import Path
from reference_repos.eddyson.src.eddyson.io.paths import input_file

import numpy as np

from reference_repos.eddyson.src.eddyson.io.hawc2 import load_coupled_hawc2_history


def load_blade_section_history(run_path, turbine_id=0, *, include_azimuth=False):
    """Return time, blade-1 nodes [t,n,3], axes [t,n,3,2], optionally azimuth [deg]."""
    metadata = input_file(run_path, 'structural_node_output.json')
    if not metadata.is_file():
        raise FileNotFoundError('Rerun coupling with write_blade_structural_nodes = true to record section frames.')
    addresses = read_json(metadata)['blade1']
    time, values, info = load_coupled_hawc2_history(run_path, turbine_id)
    columns = {}
    for column, description in enumerate(info['attribute_descriptions']):
        tag = str(description).strip()
        if tag.startswith('section_frame_blade1_'):
            if tag in columns:
                raise ValueError(f'Duplicate blade section channel: {tag}')
            if str(info['attribute_units'][column]).strip() != 'm':
                raise ValueError(f'Blade section channel must be in metres: {tag}')
            columns[tag] = column
    indices = []
    for node in range(len(addresses)):
        for point in ('center', 'axis_x', 'axis_y'):
            for axis in 'xyz':
                tag = f'section_frame_blade1_node{node}_{point}_{axis}'
                if tag not in columns:
                    raise ValueError('Exact blade-1 section frames are missing. Rerun coupling with '
                                     'write_blade_structural_nodes = true using the updated recorder. '
                                     f'Missing channel: {tag}')
                indices.append(columns[tag])
    points = values[:, indices].reshape(len(time), len(addresses), 3, 3)
    if len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError('Provide at least two finite, strictly increasing structural output times')
    if not np.isfinite(points).all() or len(addresses) < 2:
        raise ValueError('Provide finite section coordinates for at least two structural nodes')
    nodes = points[:, :, 0]
    axes = (points[:, :, 1:] - nodes[:, :, None]).swapaxes(-1, -2)
    # Quantized legacy binary histories need a small tolerance; never fit guessed axes.
    gram = np.einsum('tnki,tnkj->tnij', axes, axes)
    if not np.allclose(gram, np.eye(2), atol=0.01, rtol=0):
        raise ValueError('Recorded unit section axes are not orthonormal; check the section sensors and output precision')
    if include_azimuth:
        columns = [i for i, description in enumerate(info['attribute_descriptions'])
                   if ' '.join(str(description).lower().split()) == 'azimuth of blade 1'
                   and str(info['attribute_units'][i]).strip() == 'deg']
        if len(columns) != 1 or not np.isfinite(values[:, columns[0]]).all():
            raise ValueError('Expected one finite blade-1 azimuth channel in degrees')
        return time, nodes, axes, values[:, columns[0]]
    return time, nodes, axes


def section_cross_segments(nodes, axes, half_length):
    """Build two centred cross arms per node, preserving their native orientations."""
    if not np.isfinite(half_length) or half_length <= 0:
        raise ValueError('Cross half length must be positive and finite')
    directions = np.asarray(axes).swapaxes(-1, -2)
    return np.asarray(nodes)[..., None, None, :] + half_length * directions[..., None, :] * np.array([-1., 1.])[:, None]


def blade_section_bounds(nodes, axes, options):
    """Use one physical XYZ box for the entire animation, including all cross arms."""
    points = section_cross_segments(nodes, axes, options.cross_half_length_m).reshape(-1, 3)
    lower, upper = points.min(axis=0), points.max(axis=0)
    if not np.isfinite(options.bounds_padding) or options.bounds_padding < 0:
        raise ValueError('bounds_padding must be finite and nonnegative')
    padding = np.maximum(upper - lower, options.cross_half_length_m) * options.bounds_padding
    return np.column_stack((lower - padding, upper + padding))


def draw_blade_section_panel(ax, nodes, axes, *, time, bounds, options,
                             reference_nodes=None, azimuth=None, node_stride=1,
                             panel_aspect=None, compact=False, triad_length_points=None,
                             triad_origin=(.12, .09)):
    """Draw unscaled section geometry on an existing axes; retain the full beam line."""
    from matplotlib.collections import LineCollection
    from reference_repos.eddyson.src.eddyson.plot.qcriterion.blade import combined_view_camera

    if not isinstance(node_stride, (int, np.integer)) or node_stride < 1:
        raise ValueError('Section node stride must be a positive integer')
    selected = np.unique(np.r_[np.arange(0, len(nodes), node_stride), len(nodes) - 1])
    _, _, basis, limits = combined_view_camera('isometric', bounds, camera_offset=options.camera_offset)
    projected = np.asarray(nodes) @ basis
    segments = section_cross_segments(np.asarray(nodes)[selected], np.asarray(axes)[selected],
                                      options.cross_half_length_m) @ basis
    if options.show_reference and reference_nodes is not None:
        reference = np.asarray(reference_nodes) @ basis
        ax.plot(*reference.T, '--', color=options.reference_color,
                linewidth=options.reference_line_width, label='First saved shape')
    ax.plot(*projected.T, '-o', color=options.node_color, markevery=selected.tolist(),
            markersize=options.node_size, linewidth=options.line_width, label='Blade 1 nodes')
    for axis, (color, label) in enumerate(zip(options.axis_colors, ('Section x', 'Section y'))):
        ax.add_collection(LineCollection(segments[:, axis], colors=color,
                                         linewidths=options.cross_line_width, label=label))
    center = limits.mean(axis=1)
    aspect = panel_aspect if panel_aspect is not None else options.figure_size[1] / options.figure_size[0]
    half_height = max(np.diff(limits[1])[0] / 2, np.diff(limits[0])[0] * aspect / 2)
    half_width = half_height / aspect
    limits = center[:, None] + np.array([-1, 1]) * np.array([half_width, half_height])[:, None]
    ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[])
    ax.set_aspect('equal', adjustable='box')
    ax.grid(False)
    if compact:
        ax.text(.03, .96, '(a) Blade 1, body frame', transform=ax.transAxes, va='top')
    else:
        title = f'Blade 1, tip toward root, t = {time:.3f} s'
        if azimuth is not None:
            title += f', azimuth = {azimuth % 360:.1f} deg'
        ax.set_title(title)
        ax.set_axis_off()
    if not compact:
        ax.legend(loc='upper left', frameon=False)
    for point, label in zip(projected[[0, -1]], ('Root', 'Tip')):
        ax.annotate(label, point, xytext=(6, 0), textcoords='offset points', color=options.node_color)
    length = options.triad_length_points if triad_length_points is None else triad_length_points
    for direction, name, color in zip(np.eye(3), 'xyz', ('red', 'green', 'blue')):
        offset = length * (direction @ basis)
        ax.annotate('', xy=triad_origin, xycoords='axes fraction', xytext=offset,
                    textcoords='offset points',
                    arrowprops=dict(arrowstyle='<-', color=color, linewidth=0.9, shrinkA=0, shrinkB=0))
        ax.annotate(f'{name}b', xy=triad_origin, xycoords='axes fraction',
                    xytext=offset + [2, 2], textcoords='offset points', color=color)
    bar_x = center[0] + .35 * half_width
    bar_y = limits[1, 0] + .06 * np.diff(limits[1])[0]
    ax.plot([bar_x, bar_x + options.scale_bar_m], [bar_y, bar_y], color='black', linewidth=1.5)
    ax.annotate(f'{options.scale_bar_m:g} m', (bar_x + options.scale_bar_m / 2, bar_y),
                xytext=(0, 4), textcoords='offset points', ha='center')


def plot_blade_section_snapshot(nodes, axes, output_file, *, time, bounds, options,
                                reference_nodes=None, azimuth=None):
    """Project unscaled blade coordinates onto a fixed tip-to-root image plane."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=options.figure_size)
    try:
        draw_blade_section_panel(ax, nodes, axes, time=time, bounds=bounds, options=options,
                                  reference_nodes=reference_nodes, azimuth=azimuth)
        caption = 'Blade frame; deformation at true scale'
        if reference_nodes is not None:
            dx, dy, dz = np.asarray(nodes)[-1] - np.asarray(reference_nodes)[-1]
            caption += f'\nTip change from first frame: dx = {dx:+.3f}, dy = {dy:+.3f}, dz = {dz:+.3f} m'
        fig.text(.5, .02, caption, ha='center', va='bottom')
        fig.subplots_adjust(left=0.03, right=0.97, bottom=0.09, top=0.94)
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file


def plot_blade_section_qcriterion_snapshot(field_files, nodes, axes, output_file, *,
                                          hub, time, bounds, options, combined_options,
                                          label, colorbar_label):
    """Pair the blade-body snapshot with the standard hub-relative isometric Q panel."""
    import matplotlib.pyplot as plt
    from reference_repos.eddyson.src.eddyson.plot import settings as plot_settings
    from reference_repos.eddyson.src.eddyson.plot.qcriterion.surface import load_qcriterion_surface
    from reference_repos.eddyson.src.eddyson.plot.qcriterion.views import render_qcriterion_views, create_qcriterion_figure

    surface = load_qcriterion_surface(field_files, combined_options.iso_value).translate(-np.asarray(hub), inplace=False)
    q_options = combined_options.qcriterion
    frames = render_qcriterion_views([None, surface], ('isometric',), q_options, dpi=plt.rcParams['savefig.dpi'])
    fig, panels = create_qcriterion_figure(
        frames, ('isometric',), ['', f'(b) {label}'], options=q_options,
        settings=plot_settings, colorbar_label=colorbar_label)
    try:
        panels[0, 0].clear()
        draw_blade_section_panel(
            panels[0, 0], nodes, axes, time=time, bounds=bounds, options=options,
            node_stride=combined_options.node_stride,
            panel_aspect=frames['isometric']['aspect'], compact=True,
            triad_length_points=q_options.triad_length, triad_origin=combined_options.section_triad_origin)
        handles, labels = panels[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=combined_options.legend_anchor,
                   ncols=combined_options.legend_columns, frameon=False,
                   fontsize=plot_settings.font_size)
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file
