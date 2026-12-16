"""Reusable image grids and physical-plane animation canvases."""
import matplotlib.pyplot as plt
import numpy as np
from reference_repos.eddyson.src.eddyson.plot import settings as defaults

def gif_frame_dpi(options):
    dpi = float(options.get("dpi", defaults.gif_dpi))
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("GIF dpi must be positive and finite")
    return dpi

def _inch_axes(figure, left, bottom, width, height):
    fig_width, fig_height = figure.get_size_inches()
    return figure.add_axes((left / fig_width, bottom / fig_height, width / fig_width, height / fig_height))

def image_gif_figure(rows, columns, image_size, *, row_labels=(), colorbar=True, width=None):
    """Fixed column-width image panels; dimensions and gaps are paper inches."""
    margins, gaps = defaults.gif_image_margins, defaults.gif_panel_gaps
    width = defaults.column_width if width is None else width
    bar_space = defaults.gif_colorbar_gap + defaults.gif_colorbar_width + defaults.gif_colorbar_label_space if colorbar else 0
    panel_width = (width - margins["left"] - margins["right"] - bar_space - (columns - 1) * gaps["horizontal"]) / columns
    panel_height = panel_width * image_size[1] / image_size[0]
    header = defaults.gif_row_label_height if row_labels else 0
    height = margins["top"] + margins["bottom"] + rows * (panel_height + header) + (rows - 1) * gaps["vertical"]
    fig = plt.figure(figsize=(width, height), layout="none")
    axes = np.empty((rows, columns), dtype=object)
    for row in range(rows):
        top = height - margins["top"] - row * (panel_height + header + gaps["vertical"])
        for column in range(columns):
            left = margins["left"] + column * (panel_width + gaps["horizontal"])
            axes[row, column] = _inch_axes(fig, left, top - header - panel_height, panel_width, panel_height)
        if row_labels:
            fig.text(margins["left"] / width, (top - 0.04) / height, row_labels[row], va="top")
    bar = None
    if colorbar:
        left = width - margins["right"] - defaults.gif_colorbar_label_space - defaults.gif_colorbar_width
        bar = _inch_axes(fig, left, margins["bottom"], defaults.gif_colorbar_width,
                        height - margins["top"] - header - margins["bottom"])
    return fig, axes, bar

def plane_gif_figure(span_x, span_y, span_z, *, width=None):
    """One spanning plane above three cuts, with the same inch-per-D scale."""
    margins = defaults.gif_plane_margins
    width = defaults.column_width if width is None else width
    bar_space = defaults.gif_colorbar_gap + defaults.gif_colorbar_width + defaults.gif_colorbar_label_space
    usable = width - margins["left"] - margins["right"] - bar_space
    slot = (usable - 2 * defaults.gif_panel_gaps["horizontal"]) / 3
    scale = min(usable / span_x, slot / span_y)
    top_width, top_height = span_x * scale, span_y * scale
    cut_width, cut_height = span_y * scale, span_z * scale
    height = margins["top"] + top_height + defaults.gif_plane_row_gap + cut_height + margins["bottom"]
    fig = plt.figure(figsize=(width, height), layout="none")
    top = _inch_axes(fig, margins["left"] + (usable - top_width) / 2,
                    margins["bottom"] + cut_height + defaults.gif_plane_row_gap, top_width, top_height)
    cuts = [_inch_axes(fig, margins["left"] + column * (slot + defaults.gif_panel_gaps["horizontal"]) + (slot - cut_width) / 2,
                      margins["bottom"], cut_width, cut_height) for column in range(3)]
    left = width - margins["right"] - defaults.gif_colorbar_label_space - defaults.gif_colorbar_width
    bar = _inch_axes(fig, left, margins["bottom"], defaults.gif_colorbar_width, height - margins["top"] - margins["bottom"])
    return fig, [top, *cuts], bar

def save_gif_frame(figure, path, options):
    """Save the complete paper canvas; tight cropping must not change its width."""
    with plt.rc_context({"savefig.bbox": None}):
        figure.savefig(path, dpi=gif_frame_dpi(options), bbox_inches=None)
