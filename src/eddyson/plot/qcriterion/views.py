"""Shared hub-relative Q cameras, panel decoration and comparison/GIF figures."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
import numpy as np

from reference_repos.eddyson.src.eddyson.plot import settings as plot_settings
from reference_repos.eddyson.src.eddyson.plot.figures import velocity_colormap, layout_comparison
from reference_repos.eddyson.src.eddyson.plot.qcriterion import surface as qcriterion


def qcriterion_view(view, options, dpi):
    """Fix the camera and image bounds independently of surface extent and timestep."""
    if view not in ('side', 'isometric'):
        raise ValueError("Q view must be 'side' or 'isometric'")
    for name in ('rotor_diameter', 'isometric_zoom', 'camera_distance', 'subplot_aspect', 'render_height'):
        value = getattr(options, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if np.asarray(options.isometric_target_D).shape != (3,) or not np.isfinite(options.isometric_target_D).all():
        raise ValueError('isometric_target_D must contain three finite coordinates')
    for limits in (options.side_xlim_D, options.side_zlim_D, options.velocity_range):
        if len(limits) != 2 or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('Q view limits must be two finite, increasing values')
    offset = options.camera_distance * np.array([0., -1., 0.] if view == 'side' else [-1., -1., 1.])
    direction = -offset / np.linalg.norm(offset)
    right = np.cross(direction, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    xmin, xmax = np.asarray(options.side_xlim_D) * options.rotor_diameter
    zmin, zmax = np.asarray(options.side_zlim_D) * options.rotor_diameter
    aspect = (zmax - zmin) / (xmax - xmin) if view == 'side' else options.subplot_aspect
    half_height = (zmax - zmin) / 2
    if view == 'side':
        target = np.array([(xmin + xmax) / 2, 0., (zmin + zmax) / 2])
        extent = (xmin, xmax, zmin, zmax)
    else:
        target = np.asarray(options.isometric_target_D) * options.rotor_diameter
        half_height /= options.isometric_zoom
        half_width = half_height / aspect
        extent = (-half_width, half_width, -half_height, half_height)
    image_size = (round(options.render_height / aspect * dpi), round(options.render_height * dpi))
    return dict(camera_offset=offset, camera_target=target, half_height=half_height,
                image_size=image_size, extent=extent, aspect=aspect, right=right, up=up)


def render_qcriterion_views(surfaces, views, options, *, dpi):
    """Render hub-relative solver surfaces with identical cameras and colour scales."""
    frames = {}
    cmap = velocity_colormap.resampled(options.color_steps)
    for view in views:
        frame = qcriterion_view(view, options, dpi)
        images = []
        for surface in surfaces:
            rgb = None
            if surface is not None and surface.n_points:
                rgb = qcriterion.render_surface(
                    surface, image_size=frame['image_size'], camera_target=frame['camera_target'],
                    camera_offset=frame['camera_offset'], half_height=frame['half_height'],
                    velocity_cmap=cmap, color_steps=options.color_steps, velocity_range=options.velocity_range)
            images.append(rgb)
        frames[view] = dict(frame, images=images, available=[surface is not None for surface in surfaces])
    return frames


def create_qcriterion_figure(view_frames, row_views, labels, *, options, settings,
                             colorbar_label, unavailable_label='Unavailable'):
    """Lay out any number of solver columns, including a single isometric GIF panel."""
    fig, axes_grid = plt.subplots(len(row_views), len(labels), squeeze=False, layout='none')
    for axes, view in zip(axes_grid, row_views):
        frame = view_frames[view]
        extent = frame['extent']
        origin = options.triad_origin[view]
        for ax, available, rgb, label in zip(axes, frame['available'], frame['images'], labels):
            ax.set_facecolor('white')
            if not available:
                ax.text(.5, .5, unavailable_label, ha='center', va='center', transform=ax.transAxes)
            elif rgb is not None:
                ax.imshow(rgb, extent=extent, origin='upper', interpolation='none')
            ax.set_aspect('equal', adjustable='box')
            ax.set(xticks=[], yticks=[], xlim=extent[:2], ylim=extent[2:])
            ax.grid(False)
            ax.text(0.03, 0.96, label, transform=ax.transAxes, va='top',
                    fontsize=settings.font_size, bbox=dict(facecolor='white', edgecolor='none', pad=1))
            for spine in ax.spines.values():
                spine.set(visible=True, color='black', linewidth=plt.rcParams['axes.linewidth'])
            for axis, name, color in zip(np.eye(3), 'xyz', options.triad_colors):
                offset = options.triad_length * np.array([axis @ frame['right'], axis @ frame['up']])
                ax.annotate('', xy=origin, xycoords='axes fraction', xytext=offset,
                            textcoords='offset points',
                            arrowprops=dict(arrowstyle='<-', color=color, shrinkA=0, shrinkB=0,
                                            linewidth=options.triad_linewidth, mutation_scale=options.triad_arrowhead))
                ax.annotate(name, xy=origin, xycoords='axes fraction', xytext=offset + [1, 1],
                            textcoords='offset points', fontsize=settings.font_size, color=color)
    aspects = [view_frames[view]['aspect'] for view in row_views]
    edges = np.linspace(*options.velocity_range, options.color_steps + 1)
    cmap = velocity_colormap.resampled(options.color_steps)
    layout_comparison(
        fig, axes_grid, ScalarMappable(norm=BoundaryNorm(edges, options.color_steps), cmap=cmap),
        settings=settings, figure_width=options.figure_width, subplot_aspect=max(aspects),
        row_aspects=aspects, row_gap=options.row_gap, subplot_height=options.subplot_height,
        subplot_gap=options.subplot_gap, subplot_margins=options.subplot_margins,
        colorbar_gap=options.colorbar_gap, colorbar_width=options.colorbar_width,
        colorbar_inset=getattr(options, 'colorbar_inset', None),
        edges=edges, label=colorbar_label)
    return fig, axes_grid


def plot_qcriterion_isometric_snapshot(field_files, output_file, *, hub, iso_value, options,
                                      label, colorbar_label):
    """Save one isometric VF frame using the same kernels as the solver comparison."""
    surface = qcriterion.load_qcriterion_surface(field_files, iso_value).translate(-np.asarray(hub), inplace=False)
    frames = render_qcriterion_views([surface], ('isometric',), options, dpi=plt.rcParams['savefig.dpi'])
    fig, _ = create_qcriterion_figure(frames, ('isometric',), [label], options=options,
                                     settings=plot_settings, colorbar_label=colorbar_label)
    try:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file
