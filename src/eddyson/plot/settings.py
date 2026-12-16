"""Shared typography, paper layout and reusable rendering conventions."""
from importlib.resources import files

# Neutral canvas dimensions; select a journal explicitly for publication figures.
pt_per_inch = 72.27
text_width = 7.0
column_width = 3.35
font_size = 8
style = [str(files("eddyson.plot").joinpath("assets/vf_style.mplstyle"))]

"""Paper specific parameters: all layout dimensions are in inches."""
subplot_height = 0.8
subplot_aspect = 1.1  # Dimensionless height / width; overridden in each plot.
# Distances from canvas edges to axes borders (allow room for labels/ticks).
# Right is the minimum space beyond the outside legend.
subplot_margins = {"left": 0.45, "right": 0.0, "bottom": 0.30, "top": 0.04}
subplot_gaps = {"horizontal": 0.45, "vertical": 0.50}
legend_gap = 0.05

"""Matplotlib styling: fonts, strokes, markers and padding use native points."""
rc_params = {
    "text.usetex": False,
    "mathtext.fontset": "stix",  # Times-compatible math if usetex is disabled.
    "font.family": "serif",
    "font.serif": ["Times", "STIXGeneral", "DejaVu Serif"],  # Times via mathptmx with TeX; serif fallbacks for snapshots.
    "font.size": font_size,
    "axes.labelsize": font_size,
    "axes.titlesize": font_size,
    "xtick.labelsize": font_size,
    "ytick.labelsize": font_size,
    "legend.fontsize": font_size,
    "legend.title_fontsize": font_size,
    "legend.handlelength": 1,  # In units of the legend font size.
    "legend.handletextpad": 0.3,
    "figure.titlesize": font_size,
    "figure.labelsize": font_size,
    "lines.linewidth": 1.2,
    "axes.linewidth": 0.8,
    "axes.labelpad": 4,
    "axes.titlepad": 6,
    "grid.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.major.pad": 3.5,
    "ytick.major.pad": 3.5,
    "xtick.minor.pad": 3.4,
    "ytick.minor.pad": 3.4,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "savefig.dpi": 700,
    "savefig.bbox": None,
}


# Worker snapshots use Matplotlib text so LaTeX is not required for GIFs.
snapshot_rc_params = {
    "text.usetex": False,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "figure.constrained_layout.use": False,
}

# Snapshot and animation layout; lengths follow the existing renderer conventions.
distance_subfigures = 0.25
distance_title_colorbar = 0.09
colorbar_width = 0.4
colorbar_height = 0.03
colorbar_n_ticks = 4
axis_tick_spacing = 2.0

# Reusable animation layout in inches.

gif_dpi = 300
gif_playback_speed = 0.5
gif_image_margins = {"left": 0.10, "right": 0.08, "top": 0.32, "bottom": 0.12}
gif_plane_margins = {"left": 0.58, "right": 0.08, "top": 0.50, "bottom": 0.40}
gif_panel_gaps = {"horizontal": 0.10, "vertical": 0.12}
gif_row_label_height = 0.18
gif_plane_row_gap = 0.55
gif_colorbar_width = 0.08
gif_colorbar_gap = 0.10
gif_colorbar_label_space = 0.30
gif_colorbar_ticks = 4
