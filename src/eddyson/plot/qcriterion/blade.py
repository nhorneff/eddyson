"""Time matching and shared 1x2 blade/Q rendering for coupled snapshots."""
from pathlib import Path

import numpy as np


def match_snapshot_times(timesteps, coarse_dt, structural_times, tolerance=1e-7, *, output_times=None):
    """Return (VF step, physical time, HAWC2 row), excluding nonoverlapping times."""
    times = np.asarray(structural_times, dtype=float)
    if not np.isfinite(coarse_dt) or coarse_dt <= 0:
        raise ValueError('Recorded coarse timestep must be positive and finite')
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Structural times must be finite and strictly increasing')
    recorded = {record['vf_step']: record for record in output_times} if output_times is not None else None
    if recorded is not None and len(recorded) != len(output_times):
        raise ValueError('Duplicate coarse steps in recorded output timestamps')
    matched = []
    for step in sorted(timesteps):
        time = step * coarse_dt
        if time < times[0] - tolerance or time > times[-1] + tolerance:
            continue
        if recorded is not None:
            record = recorded.get(step)
            if record is None or not record['fields']:
                raise ValueError(f'VF step {step} has no recorded field timestamp')
            clocks = [record['time_s'], record['hawc2_time_s']]
            if record['alm']:
                clocks.append(record['alm_time_s'])
            if not np.isfinite(clocks).all() or not np.allclose(clocks, time, rtol=0, atol=tolerance):
                raise ValueError(f'VF step {step} ({time:g} s) has inconsistent recorded field/HAWC2/ALM times: {clocks}')
        right = min(int(np.searchsorted(times, time)), len(times)-1)
        row = min((max(0, right-1), right), key=lambda index: abs(times[index]-time))
        if abs(times[row]-time) > tolerance:
            raise ValueError(f'VF t={time:g} s has no matching structural sample; nearest is {times[row]:g} s')
        matched.append((step, time, row))
    if not matched:
        raise ValueError('No VF snapshots overlap the saved structural output times')
    return matched


def combined_view_camera(view, bounds_d, *, camera_offset=None):
    """Orthographic camera and screen basis shared by VTK and node projection."""
    from itertools import product

    bounds = np.asarray(bounds_d, dtype=float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(np.diff(bounds, axis=1) <= 0):
        raise ValueError('View bounds must be three finite increasing pairs')
    if view not in ('side', 'isometric'):
        raise ValueError("View must be 'side' or 'isometric'")
    offset = np.asarray(camera_offset if camera_offset is not None else
                        ([0., -1., 0.] if view == 'side' else [1., -1., 1.]), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset[:2]) == 0:
        raise ValueError('Camera offset must be finite and not parallel to the z axis')
    forward = -offset / np.linalg.norm(offset)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    basis = np.column_stack((right, up))
    screen = np.array(list(product(*bounds))) @ basis
    limits = np.column_stack((screen.min(axis=0), screen.max(axis=0)))
    return bounds.mean(axis=1), offset, basis, limits


def plot_blade_qcriterion_snapshot(field_files, blades, output_file, *, hub, time, settings, view=None, bounds_d=None):
    """Render synchronized native-resolution Q and structural nodes on equal-scale panels."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm
    from reference_repos.eddyson.src.eddyson.plot.blade.nodes import draw_blade_nodes
    from reference_repos.eddyson.src.eddyson.plot.qcriterion.surface import load_qcriterion_surface, render_surface
    from reference_repos.eddyson.src.eddyson.plot.figures import velocity_colormap
    from reference_repos.eddyson.src.eddyson.plot.figures import layout_comparison

    diameter = settings.qcriterion_gif_diameter
    view = settings.blade_qcriterion_view if view is None else view
    if bounds_d is None:
        bounds_d = [settings.blade_qcriterion_xlim_D, settings.blade_qcriterion_ylim_D,
                    settings.blade_qcriterion_zlim_D]
    target, offset, basis, limits = combined_view_camera(view, bounds_d)
    xlim, zlim = limits
    aspect = (zlim[1] - zlim[0]) / (xlim[1] - xlim[0])
    height = settings.qcriterion_gif_image_height
    steps = settings.qcriterion_gif_color_steps
    velocity_range = settings.qcriterion_gif_velocity_range
    cmap = velocity_colormap.resampled(steps)
    edges = np.linspace(*velocity_range, steps+1)
    surface = load_qcriterion_surface(field_files, settings.qcriterion_gif_iso_value)
    surface.translate(-np.asarray(hub), inplace=True)
    # Clip in physical XYZ coordinates, so an oblique view cannot reveal distant wake.
    if surface.n_points:
        surface = surface.clip_box(bounds=(np.asarray(bounds_d) * diameter).ravel(), invert=False)
    rgb = render_surface(surface, image_size=(round(height/aspect), height),
                         camera_target=target * diameter,
                         camera_offset=offset * diameter * 10,
                         half_height=(zlim[1] - zlim[0]) * diameter / 2,
                         velocity_cmap=cmap, color_steps=steps, velocity_range=velocity_range)
    fig, axes = plt.subplots(1, 2, squeeze=False, layout='none')
    try:
        projected = []
        for blade in blades:
            screen = ((np.asarray(blade) - hub) / diameter) @ basis
            projected.append(np.column_stack((screen[:, 0], np.zeros(len(screen)), screen[:, 1])))
        draw_blade_nodes(axes[0, 0], projected, hub=np.zeros(3), rotor_diameter=1.,
                         xlim_d=xlim, zlim_d=zlim, colors=settings.blade_gif_colors,
                         node_size=settings.blade_gif_node_size, line_width=settings.blade_gif_line_width)
        axes[0, 0].set_title('')
        axes[0, 1].imshow(rgb, extent=(*xlim, *zlim), origin='upper', interpolation='none')
        for ax, label in zip(axes.flat, ('(a) Structural nodes', '(b) Q-criterion')):
            ax.set(xlim=xlim, ylim=zlim, xlabel='x/D from hub' if view == 'side' else 'Screen horizontal / D from hub',
                   ylabel='z/D from hub' if view == 'side' else 'Screen vertical / D from hub')
            ax.set_aspect('equal', adjustable='box')
            ax.text(.03, .96, f'{label}\nt = {time:.2f} s', transform=ax.transAxes, va='top',
                    bbox=dict(facecolor='white', edgecolor='none', pad=1))
        axes[0, 0].legend(loc='lower right')
        axes[0, 1].set_ylabel('')
        layout_comparison(fig, axes,
                          ScalarMappable(norm=BoundaryNorm(edges, steps), cmap=cmap),
                          settings=settings, figure_width=settings.blade_qcriterion_figure_width,
                          subplot_aspect=aspect, subplot_height=settings.blade_qcriterion_panel_height,
                          coordinate_labels=True, edges=edges, label=r'$|u|$ [m/s]')
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file
