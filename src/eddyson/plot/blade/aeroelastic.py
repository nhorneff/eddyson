"""Blade-body geometry and synchronized LES / AL / FEM snapshot rendering."""
from pathlib import Path

import numpy as np

from reference_repos.eddyson.src.eddyson.plot.qcriterion.blade import combined_view_camera


def actuator_nodes_in_blade_frame(alm_file, global_nodes, body_nodes, blade_count):
    """Register matching deformed FEM points, then transform VF's ordered AL points.

    The two FEM arrays describe the same instantaneous shape in different frames.
    Their rigid registration removes rotor rotation, pitch and whole-body motion;
    it does not fit the undeformed blade or infer elastic deformation from AL points.
    VF's Blade array is a mask, with successive root-to-tip blocks for each blade.
    """
    import pyvista as pv

    global_nodes, body_nodes = np.asarray(global_nodes), np.asarray(body_nodes)
    if (global_nodes.shape != body_nodes.shape or body_nodes.ndim != 2
            or body_nodes.shape[1] != 3 or len(body_nodes) < 3
            or not np.isfinite([global_nodes, body_nodes]).all()):
        raise ValueError('Provide matching finite global/body FEM arrays with at least three nodes')
    global_center, body_center = global_nodes.mean(axis=0), body_nodes.mean(axis=0)
    source, target = global_nodes - global_center, body_nodes - body_center
    left, singular, right = np.linalg.svd(source.T @ target)
    if singular[1] < singular[0] * 1e-10:
        raise ValueError('Collinear FEM nodes cannot determine the blade-body frame')
    rotation = left @ np.diag([1., 1., np.linalg.det(left @ right)]) @ right
    if not np.allclose(source @ rotation, target, rtol=0, atol=0.002):
        raise ValueError('Global and body FEM nodes do not describe the same shape/time (2 mm tolerance)')
    mesh = pv.read(alm_file)
    if 'Blade' not in mesh.point_data or 'Hub' not in mesh.point_data:
        raise ValueError('AL snapshot requires Blade and Hub point masks')
    points = np.asarray(mesh.points)[np.asarray(mesh['Blade']) > 0]
    if blade_count < 1 or len(points) % blade_count or len(points) // blade_count < 2:
        raise ValueError('AL snapshot must contain equal, ordered node blocks for every blade')
    if np.count_nonzero(mesh['Hub']) != 1 or not np.isfinite(points).all():
        raise ValueError('Expected one turbine hub and finite AL coordinates')
    return (np.split(points, blade_count)[0] - global_center) @ rotation + body_center


def blade_reference_geometry(source_file, geometry, options):
    """Project a windIO blade or historical STL into unpitched HAWC2 coordinates.

    For the legacy QBlade export, (x,y,z) maps to HAWC2 blade (-y,x,z-root). Match the nominal
    STL span to the archived HTC span, as in the existing turbine STL workflow.
    c2_def is the half-chord line; c3/4 is -c/4 along local section x (toward LE).
    Airfoil curves are plane cuts of the supplied FFA-W3 surface, not symbols.
    """
    import pyvista as pv
    from vtkmodules.vtkRenderingCore import vtkCamera
    from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

    c2 = np.asarray(geometry.body_centerlines['blade1'])
    centers = c2[:, :3]
    if len(centers) < 3 or np.any(np.diff(centers[:, 2]) <= 0):
        raise ValueError('Archived blade1 c2_def must have increasing root-to-tip z coordinates')
    windio = None
    if Path(source_file).suffix in ('.yaml', '.yml'):
        from reference_repos.eddyson.src.eddyson.plot.geometry.windio import blade_geometry
        windio = blade_geometry(source_file, centers[:, 2], options.section_fractions)
        mesh, centers = windio['mesh'], windio['centers']
    else:
        mesh = pv.read(source_file).clean()
    points = np.asarray(mesh.points, dtype=float)
    span = np.ptp(points[:, 2])
    if not span > 0:
        raise ValueError('Blade surface must have positive z span')
    span_scale = 1.
    if windio is None:
        points = points[:, [1, 0, 2]].copy()
        points[:, 0] *= -1
        span_scale = np.ptp(centers[:, 2]) / span
        points[:, 2] = (points[:, 2] - points[:, 2].min()) * span_scale + centers[0, 2]
        mesh.points = points
    bounds = np.column_stack((points.min(axis=0), points.max(axis=0)))
    target, offset, basis, _ = combined_view_camera('isometric', bounds, camera_offset=options.camera_offset)
    pitch = np.radians(getattr(options, 'blade_pitch_deg', 0.0))
    if not np.isfinite(pitch):
        raise ValueError('Blade display pitch must be finite')
    # Rotate the display, preserving physical coordinates and native chord mappings.
    rotation = np.array([[np.cos(pitch), -np.sin(pitch), 0.],
                         [np.sin(pitch), np.cos(pitch), 0.], [0., 0., 1.]])
    basis = rotation.T @ basis
    offset = rotation.T @ offset
    if not np.isfinite(options.horizontal_scale) or options.horizontal_scale <= 0:
        raise ValueError('Horizontal screen scale must be finite and positive')
    basis[:, 0] *= options.horizontal_scale
    angle = np.radians(options.screen_rotation_deg)
    if not np.isfinite(angle):
        raise ValueError('Blade screen rotation must be finite')
    basis = basis @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    camera = vtkCamera()
    camera.SetPosition(*(target + offset * np.ptp(centers[:, 2]) * 10))
    camera.SetFocalPoint(*target)
    camera.SetViewUp(0, 0, 1)
    camera.ParallelProjectionOn()
    silhouette = vtkPolyDataSilhouette()
    silhouette.SetInputData(mesh)
    silhouette.SetCamera(camera)
    silhouette.SetDirectionToCameraVector()  # Match the orthographic screen projection.
    silhouette.SetEnableFeatureAngle(False)
    silhouette.SetBorderEdges(True)  # Keep open trailing-edge seams and root/tip boundaries.
    silhouette.Update()
    outline = pv.wrap(silhouette.GetOutput())
    fractions = np.asarray(options.section_fractions)
    if fractions.ndim != 1 or not len(fractions) or not np.isfinite(fractions).all() or np.any((fractions <= 0) | (fractions >= 1)):
        raise ValueError('Airfoil section fractions must lie strictly between root and tip')
    sections = ([pv.lines_from_points(section, close=True) for section in windio['sections']] if windio else
                [mesh.slice(normal=(0, 0, 1), origin=(0, 0, centers[0, 2] + fraction * np.ptp(centers[:, 2])))
                 for fraction in fractions])
    curves = []
    # VTK silhouette and plane cuts contain two-point line cells, without triangulation edges.
    for curve in [outline, *sections]:
        if not curve.n_lines or np.any(curve.lines.reshape(-1, 3)[:, 0] != 2):
            raise ValueError('Expected nonempty STL silhouette/airfoil line segments')
        curves.append((curve.points @ basis)[curve.lines.reshape(-1, 3)[:, 1:]])
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    chord = windio['chord'] if windio else np.interp(stations, geometry.aero_radius, geometry.aero_chord)
    twist = np.radians(c2[:, 3])
    chord_direction = (windio['chord_direction'] if windio else
                       np.column_stack((np.cos(twist), np.sin(twist), np.zeros(len(twist)))))
    c34 = centers - .25 * chord[:, None] * chord_direction
    connector_z = centers[0, 2] + fractions * np.ptp(centers[:, 2])
    connectors = np.array([[np.interp(connector_z, centers[:, 2], curve[:, axis])
                            for axis in range(3)] for curve in (centers, c34)]).transpose(2, 0, 1)
    if windio:
        connectors = np.stack([windio['section_centers'], windio['section_c34']], axis=1)
    return dict(outline=curves[0], airfoils=np.concatenate(curves[1:]),
                centerline=centers @ basis, c34=c34 @ basis, connectors=connectors @ basis,
                surface_points=points @ basis, basis=basis, chord=chord,
                chord_direction=chord_direction, stl_span_scale=span_scale, centerline_xyz=centers)


def structural_chord_segments(nodes, axes, chord, chord_local):
    """Transport the aerodynamic LE–TE chord through the recorded element rotation.

    chord_local is the undeformed aerodynamic chord expressed in the native
    undeformed element frame, not the element x axis or the first saved shape.
    """
    nodes, axes, chord, chord_local = map(np.asarray, (nodes, axes, chord, chord_local))
    if (nodes.ndim < 2 or nodes.shape[-1] != 3 or axes.shape != (*nodes.shape, 2)
            or chord.shape != (nodes.shape[-2],) or not np.isfinite(nodes).all()
            or chord_local.shape != (nodes.shape[-2], 3) or not np.isfinite(chord_local).all()
            or not np.allclose(np.linalg.norm(chord_local, axis=-1), 1., atol=1e-8)
            or not np.isfinite(axes).all() or not np.isfinite(chord).all() or np.any(chord <= 0)):
        raise ValueError('Provide finite FEM nodes, matching section axes and positive nodal chords')
    element_frames = np.concatenate([axes, np.cross(axes[..., 0], axes[..., 1])[..., None]], axis=-1)
    direction = np.einsum('...nij,nj->...ni', element_frames, chord_local)
    return nodes[..., None, :] + .5 * chord[:, None, None] * direction[..., None, :] * np.array([-1., 1.])[:, None]


def blade_panel_limits(reference, actuator_history, structural_history, options, *, structural_axes=None):
    """One screen box for both blade panels and every saved frame."""
    points = np.concatenate([reference['surface_points'], reference['c34'],
                             np.asarray(actuator_history).reshape(-1, 3) @ reference['basis'],
                             np.asarray(structural_history).reshape(-1, 3) @ reference['basis']])
    if options.show_chordlines:
        chords = structural_chord_segments(structural_history, structural_axes, reference['chord'], reference['chord_local'])
        points = np.concatenate([points, chords.reshape(-1, 3) @ reference['basis']])
    if not np.isfinite(points).all() or not np.isfinite(options.bounds_padding) or options.bounds_padding < 0:
        raise ValueError('Blade coordinates must be finite and padding nonnegative')
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) / 2
    aspect = options.qcriterion.subplot_aspect
    half_height = max((upper[1] - lower[1]) / 2, (upper[0] - lower[0]) * aspect / 2)
    half_height *= 1 + 2 * options.bounds_padding
    return center[:, None] + np.array([-1., 1.]) * np.array([half_height / aspect, half_height])[:, None]


def plot_aeroelastic_snapshot(field_files, actuator_nodes, structural_nodes, output_file, *,
                              hub, time, reference, blade_limits, options, structural_axes=None):
    """LES wake at left; native AL and FEM chains over the same undeformed blade."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from reference_repos.eddyson.src.eddyson.plot import settings as plot_settings
    from reference_repos.eddyson.src.eddyson.plot.qcriterion.surface import load_qcriterion_surface
    from reference_repos.eddyson.src.eddyson.plot.qcriterion.views import render_qcriterion_views, create_qcriterion_figure

    surface = load_qcriterion_surface(field_files, options.iso_value).translate(-np.asarray(hub), inplace=False)
    frames = render_qcriterion_views([surface, None, None], ('isometric',), options.qcriterion,
                                    dpi=plt.rcParams['savefig.dpi'])
    fig, panels = create_qcriterion_figure(frames, ('isometric',), ['', '', ''],
                                          options=options.qcriterion, settings=plot_settings,
                                          colorbar_label=r'$|u|$ [m/s]')
    try:
        for ax, nodes, color, stride in zip(panels[0, 1:], (actuator_nodes, structural_nodes),
                (options.al_color, options.structural_color),
                (options.al_node_stride, options.structural_node_stride)):
            if not isinstance(stride, (int, np.integer)) or stride < 1:
                raise ValueError('Node marker strides must be positive integers')
            ax.clear()
            ax.add_collection(LineCollection(reference['outline'], colors=options.outline_color,
                                             linewidths=options.outline_width))
            ax.add_collection(LineCollection(reference['airfoils'], colors=options.airfoil_color,
                                             linewidths=options.outline_width))
            if options.show_connectors:
                ax.add_collection(LineCollection(reference['connectors'], colors=options.connector_color,
                                                 linewidths=options.outline_width))
            for curve, line_color in ((reference['c34'], options.al_color),
                                       (reference['centerline'], options.structural_color)):
                ax.plot(*curve.T, color=line_color, linestyle=options.reference_linestyle,
                        linewidth=options.line_width)
            screen = np.asarray(nodes) @ reference['basis']
            selected = np.unique(np.r_[np.arange(0, len(screen), stride), len(screen) - 1])
            if options.show_chordlines and ax is panels[0, 2]:
                chords = structural_chord_segments(structural_nodes, structural_axes, reference['chord'], reference['chord_local'])
                ax.add_collection(LineCollection(chords[selected] @ reference['basis'],
                                                 colors=options.chord_color, linewidths=options.line_width))
            ax.plot(*screen.T, linestyle=options.deformed_linestyle, marker='o', color=color, linewidth=options.line_width,
                    markersize=options.node_size, markevery=selected.tolist())
            ax.set(xlim=blade_limits[0], ylim=blade_limits[1], xticks=[], yticks=[])
            ax.set_aspect('equal', adjustable='box')
            ax.grid(False)
        for ax, label in zip(panels.flat, options.panel_labels):
            ax.set_title(label)
        handles = [Line2D([], [], color=color, linestyle=style, marker=marker,
                           linewidth=options.line_width, markersize=options.node_size)
                   for color in (options.al_color, options.structural_color)
                   for style, marker in ((options.reference_linestyle, ''), (options.deformed_linestyle, ''), ('None', 'o'))]
        labels = list(options.legend_labels)
        if options.show_chordlines:
            handles.append(Line2D([], [], color=options.chord_color, linewidth=options.line_width))
            labels.append(options.chord_label)
        handles, labels = [handles[i] for i in options.legend_order], [labels[i] for i in options.legend_order]
        # Keep AL, FEM and chord entries in their own legend columns.
        padding = (-len(handles)) % options.legend_columns
        handles.extend(Line2D([], [], linestyle='None') for _ in range(padding))
        labels.extend([''] * padding)
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .01),
                   ncols=options.legend_columns,
                   columnspacing=getattr(options, 'legend_columnspacing', plt.rcParams['legend.columnspacing']),
                   frameon=False)
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file
