"""Reusable figure layout and shared colour-map loading."""
import numpy as np
from reference_repos.eddyson.src.eddyson.plot import settings as defaults
from reference_repos.eddyson.src.eddyson.plot.colors import velocity_colormap

velocity_colormap = velocity_colormap

def create_figure(ncols, *, height, aspect, margins=None, gap=None):
    """Create one row of axes with explicit whitespace and calculated width.

    height is total figure height in inches; margins and gap are inches.
    aspect is axes height / width. This legacy helper calculates canvas width;
    use layout_paper_figure() for a fixed paper width. Margins run from the canvas edge to the axes border,
    including space for tick labels, axis labels and titles. The right margin
    is retained beyond the legend by add_figure_legend().
    """
    import matplotlib.pyplot as plt

    margins = {**defaults.subplot_margins, **(margins or {})}
    gap = defaults.subplot_gaps["horizontal"] if gap is None else gap
    axes_height = height - margins["top"] - margins["bottom"]
    if ncols < 1 or aspect <= 0 or axes_height <= 0:
        raise ValueError("Use positive ncols/aspect and height greater than top + bottom margins")
    if gap < 0 or any(value < 0 for value in margins.values()):
        raise ValueError("Margins and gap must be nonnegative")
    axes_width = axes_height / aspect
    width = margins["left"] + ncols * axes_width + (ncols - 1) * gap + margins["right"]
    fig = plt.figure(figsize=(width, height), layout="none")
    axes = []
    for index in range(ncols):
        left = margins["left"] + index * (axes_width + gap)
        ax = fig.add_axes((left / width, margins["bottom"] / height,
                           axes_width / width, axes_height / height))
        ax.set_box_aspect(aspect)
        axes.append(ax)
    return fig, axes


def add_figure_legend(fig, axes, *, margins=None, gap=None):
    """Reserve measured legend width inside the canvas, outside the axes.

    Margins and gap are in inches. This legacy helper expands canvas width.
    Call once after plotting. Export with bbox_inches=None to preserve the
    chosen height and margins rather than cropping the canvas.
    """
    margins = {**defaults.subplot_margins, **(margins or {})}
    gap = defaults.legend_gap if gap is None else gap
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        return
    width, height = fig.get_size_inches()
    positions = [ax.get_position().frozen() for ax in axes]
    right = max(position.x1 for position in positions) * width
    center_y = (positions[0].y0 + positions[0].y1) / 2
    options = {"frameon": False, "loc": "center left", "borderaxespad": 0,
               "bbox_to_anchor": (1, center_y)}
    figure_legend = fig.legend(handles, labels, **options)
    fig.canvas.draw()
    legend_width = figure_legend.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    new_width = right + gap + legend_width + margins["right"]
    fig.set_size_inches(new_width, height, forward=True)
    for ax, position in zip(axes, positions):
        ax.set_position((position.x0 * width / new_width, position.y0,
                         position.width * width / new_width, position.height))
    figure_legend.set_bbox_to_anchor(((right + gap) / new_width, center_y))


def layout_paper_figure(fig, axes, figure_legend=None, *, width, aspect,
                        height=None, margins=None, gaps=None, legend_spacing=None):
    """Position an existing rectangular grid without stretching or cropping.

    All layout dimensions are inches; aspect is subplot height / width.
    width is the final canvas width (choose text_width or column_width).
    height overrides the shared defaults.subplot_height, not the total figure height.
    Pass a 2-D axes array (plt.subplots(..., squeeze=False)). Margins and gaps
    measure axes borders, so they must allow room for labels and ticks. The
    right margin is a minimum beyond the legend; all spare width goes there.
    The legend is centered beside the grid and must fit within its height.
    Call after setting labels/limits and creating a normal fig.legend().
    Omit figure_legend for a grid with a legend inside one of its panels.
    Do not subsequently use tight/constrained layout or bbox_inches='tight'.
    """
    import math
    import numpy as np

    margins = {**defaults.subplot_margins, **(margins or {})}
    gaps = {**defaults.subplot_gaps, **(gaps or {})}
    legend_spacing = defaults.legend_gap if legend_spacing is None else legend_spacing
    if figure_legend is None:
        legend_spacing = 0
    axes = np.asarray(axes, dtype=object)
    if axes.ndim != 2 or axes.size == 0:
        raise ValueError("Pass a nonempty 2-D axes array (squeeze=False)")
    if any(ax.figure is not fig for ax in axes.flat):
        raise ValueError("All axes must belong to fig")
    height = defaults.subplot_height if height is None else height
    if any(not math.isfinite(v) or v <= 0 for v in (width, height, aspect)):
        raise ValueError("width, height and aspect must be finite and positive")
    if any(not math.isfinite(v) or v < 0
           for v in (*margins.values(), *gaps.values(), legend_spacing)):
        raise ValueError("Margins and gaps must be finite and nonnegative")

    rows, cols = axes.shape
    subplot_width = height / aspect
    grid_width = cols * subplot_width + (cols - 1) * gaps["horizontal"]
    grid_height = rows * height + (rows - 1) * gaps["vertical"]
    total_height = margins["bottom"] + grid_height + margins["top"]
    legend_left = margins["left"] + grid_width + legend_spacing

    # Measure the actual labels at the configured font size before committing.
    legend_width = legend_height = 0
    if figure_legend is not None:
        fig.canvas.draw()
        legend_box = figure_legend.get_window_extent(fig.canvas.get_renderer())
        legend_width, legend_height = legend_box.size / fig.dpi
    required_width = legend_left + legend_width + margins["right"]
    if required_width > width + 1e-9:
        raise ValueError(
            f"Paper layout needs {required_width:.3f} in, but width is {width:.3f} in "
            f"(subplots {grid_width:.3f} in, legend {legend_width:.3f} in). "
            "Increase aspect (narrower subplots), reduce height, use fewer columns, "
            "shorten legend labels, or choose text_width."
        )
    if legend_height > grid_height + 1e-9:
        raise ValueError(
            f"Legend height {legend_height:.3f} in exceeds grid height "
            f"{grid_height:.3f} in; shorten the legend or increase subplot height."
        )

    fig.set_layout_engine("none")
    fig.set_size_inches(width, total_height, forward=True)
    for (row, col), ax in np.ndenumerate(axes):
        left = margins["left"] + col * (subplot_width + gaps["horizontal"])
        bottom = margins["bottom"] + (rows - 1 - row) * (height + gaps["vertical"])
        ax.set_position((left / width, bottom / total_height,
                         subplot_width / width, height / total_height))
        ax.set_box_aspect(aspect)
    if figure_legend is not None:
        figure_legend.set_loc("center left")
        figure_legend.borderaxespad = 0
        figure_legend.set_bbox_to_anchor(
            (legend_left / width, (margins["bottom"] + grid_height / 2) / total_height),
            transform=fig.transFigure,
        )

def layout_geometry_comparison(fig, axes, *, aspect, width, gap=0.08):
    """Fit three equal-scale panels using explicit script-owned dimensions."""
    margins = {**defaults.subplot_margins, 'left': max(.55, defaults.subplot_margins['left']),
               'bottom': max(.45, defaults.subplot_margins['bottom']),
               'top': max(.16, defaults.subplot_margins['top']), 'right': .03}
    legend = fig.legend([], [], frameon=False, borderaxespad=0, borderpad=0)
    available = width - margins['left'] - margins['right'] - defaults.legend_gap - 2 * gap
    try:
        layout_paper_figure(fig, axes, legend, width=width, height=available / 3 * aspect,
                            aspect=aspect, margins=margins, gaps={'horizontal': gap})
    finally:
        legend.remove()
    for ax in axes.flat:
        ax.set_box_aspect(None)
        ax.set_aspect('equal', adjustable='box')


def layout_comparison(fig, axes_grid, mappable, *, settings, figure_width,
                      subplot_aspect, edges, label, subplot_height=None, coordinate_labels=False,
                      subplot_gap=None, colorbar_format=None, subplot_margins=None,
                      colorbar_gap=0.12, colorbar_width=0.10, row_aspects=None, row_gap=None,
                      row_colorbars=None, equal_scaling=True, colorbar_inset=None):
    """Use an explicit panel height in inches; None retains automatic width fitting.

    Panel width is height / aspect. Requested height is an upper bound when
    the chosen figure width cannot accommodate all panels and colourbar.
    Equal physical scaling fits the actual axes inside that allocated box;
    unused space is retained when the data and box aspect ratios differ.
    The colourbar follows the actual axes height. Optional margins and colourbar
    spacing override the shared defaults without changing other plots.
    row_aspects gives each row its own height / width while keeping column widths equal.
    subplot_height bounds the tallest row; row_gap is in inches.
    row_colorbars optionally supplies (mappable, edges, label) for each row
    instead of a single colourbar spanning the grid. Set equal_scaling=False
    to fill the requested subplot aspect instead of preserving physical x/y scale.
    colorbar_inset places a horizontal scale inside the first panel using axes fractions.
    """
    if not np.isfinite(subplot_aspect) or subplot_aspect <= 0:
        raise ValueError('subplot_aspect must be finite and positive')
    if subplot_height is not None and (not np.isfinite(subplot_height) or subplot_height <= 0):
        raise ValueError('subplot_height must be finite and positive, or None')
    subplot_gap = settings.subplot_gaps['horizontal'] if subplot_gap is None else subplot_gap
    if not np.isfinite(subplot_gap) or subplot_gap < 0:
        raise ValueError('subplot_gap must be finite and nonnegative')
    if not np.isfinite(colorbar_gap) or colorbar_gap < 0:
        raise ValueError('colorbar_gap must be finite and nonnegative')
    if not np.isfinite(colorbar_width) or colorbar_width <= 0:
        raise ValueError('colorbar_width must be finite and positive')
    if colorbar_inset is not None:
        box = np.asarray(colorbar_inset, dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                or np.any(box[2:] <= 0) or np.any(box[:2] + box[2:] > 1)):
            raise ValueError('colorbar_inset must be a positive box inside the first panel')
        if row_colorbars is not None:
            raise ValueError('An inset colorbar requires one shared colour scale')
    rows, columns = axes_grid.shape
    aspects = np.full(rows, subplot_aspect) if row_aspects is None else np.asarray(row_aspects, dtype=float)
    if aspects.shape != (rows,) or not np.isfinite(aspects).all() or np.any(aspects <= 0):
        raise ValueError('row_aspects must contain one finite positive aspect per row')
    layout_aspect = float(aspects.max())
    row_gap = settings.subplot_gaps['vertical'] if row_gap is None else row_gap
    if not np.isfinite(row_gap) or row_gap < 0:
        raise ValueError('row_gap must be finite and nonnegative')
    bar_width, bar_gap = colorbar_width, colorbar_gap  # inches
    scales = [(mappable, edges, label)] if row_colorbars is None else row_colorbars
    if len(scales) != (1 if row_colorbars is None else rows):
        raise ValueError('row_colorbars must contain one scale per row')
    colorbars = []
    for row_mappable, row_edges, row_label in scales:
        cax = (fig.add_axes((0.8, 0.2, 0.03, 0.6)) if colorbar_inset is None
               else axes_grid[0, 0].inset_axes(colorbar_inset))
        colorbar = fig.colorbar(row_mappable, cax=cax, boundaries=row_edges,
                               ticks=row_edges[::2],
                               orientation='vertical' if colorbar_inset is None else 'horizontal', drawedges=True,
                               format=colorbar_format)
        colorbar.set_label(row_label, fontsize=settings.font_size)
        if colorbar_inset is not None:
            colorbar.ax.xaxis.set_label_position('top')
            colorbar.ax.xaxis.labelpad = 2
        colorbars.append(colorbar)
    # Measure tick/quantity labels using the configured typography.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    decoration = max(max(0., (bar.ax.get_tightbbox(renderer).x1
                              - bar.ax.get_window_extent(renderer).x1) / fig.dpi)
                     for bar in colorbars)
    margins = {**settings.subplot_margins, **(subplot_margins or {})}
    if coordinate_labels:
        margins['left'] = max(margins['left'], 0.65)
        margins['bottom'] = max(margins['bottom'], 0.45)
    margins['top'] = max(margins['top'], 0.10)  # colourbar endpoint label
    reserve = bar_gap + bar_width + decoration + 0.04 if colorbar_inset is None else 0
    panel_width = (figure_width - margins['left'] - margins['right']
                   - reserve - settings.legend_gap - (columns - 1) * subplot_gap) / columns
    if panel_width <= 0:
        raise ValueError('figure_width cannot fit panels and colourbar labels')
    panel_height = panel_width * layout_aspect if subplot_height is None else subplot_height
    if panel_height > panel_width * layout_aspect:
        print(f'Layout: fitting panel height from {panel_height:.3f} to '
              f'{panel_width * layout_aspect:.3f} in to respect figure_width.')
        panel_height = panel_width * layout_aspect
    legend = fig.legend([], [], frameon=False, borderaxespad=0, borderpad=0)
    layout_paper_figure(fig, axes_grid, legend, width=figure_width, height=panel_height,
                        aspect=layout_aspect, margins={**margins, 'right': margins['right'] + reserve},
                        gaps={'horizontal': subplot_gap, 'vertical': row_gap},
                        legend_spacing=settings.legend_gap)
    legend.remove()
    if row_aspects is not None:
        # Pack different row heights into the same column grid without stretching images.
        heights = panel_height * aspects / layout_aspect
        figure_height = margins['bottom'] + heights.sum() + (rows - 1) * row_gap + margins['top']
        fig.set_size_inches(figure_width, figure_height, forward=True)
        for row, axes in enumerate(axes_grid):
            bottom = margins['bottom'] + heights[row + 1:].sum() + (rows - row - 1) * row_gap
            for ax in axes:
                pos = ax.get_position(original=True)
                ax.set_position((pos.x0, bottom / figure_height, pos.width, heights[row] / figure_height))
    # Keep coordinate limits fixed; optionally preserve equal physical x/y scale.
    for (row, _), ax in np.ndenumerate(axes_grid):
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.set_box_aspect(None if equal_scaling else aspects[row])
        ax.set_aspect('equal' if equal_scaling else 'auto',
                      adjustable='box' if equal_scaling else 'datalim')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    fig.canvas.draw()
    for row, (colorbar, (_, bar_edges, _)) in enumerate(zip(colorbars, scales)):
        if colorbar_inset is not None:
            colorbar.set_ticks(np.asarray(bar_edges)[np.unique(
                np.linspace(0, len(bar_edges) - 1, 3).round().astype(int))])
            continue
        top = axes_grid[0 if row_colorbars is None else row, -1].get_position()
        bottom = axes_grid[-1 if row_colorbars is None else row, -1].get_position()
        bar_height = top.y1 - bottom.y0
        colorbar.ax.set_position((top.x1 + bar_gap / figure_width, bottom.y0,
                                 bar_width / figure_width, bar_height))
        tick_count = max(2, min(9, int(bar_height * fig.get_size_inches()[1] / 0.22) + 1))
        colorbar.set_ticks(np.asarray(bar_edges)[np.unique(
            np.linspace(0, len(bar_edges)-1, tick_count).round().astype(int))])
    return colorbars[0] if row_colorbars is None else colorbars
