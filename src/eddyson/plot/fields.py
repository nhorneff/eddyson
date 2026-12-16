"""Plane colormaps, wake-profile plots and grouped snapshot rendering."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from reference_repos.eddyson.src.eddyson.plot.figures import layout_comparison
from matplotlib import colors as mcolors
from matplotlib.collections import PolyCollection
import numpy as np

from reference_repos.eddyson.src.eddyson.flow import fields as physics
from reference_repos.eddyson.src.eddyson.plot.geometry import planes
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read
from reference_repos.eddyson.src.eddyson.plot import settings as settings

from reference_repos.eddyson.src.eddyson.plot.geometry.planes import plane_axes, plane_normal_axis
axis_labels = ("x", "y", "z")


def group_layout(plane_kind: str, n_planes: int):
    n_planes = max(int(n_planes), 1)
    if plane_kind == "xplane":
        ncols = max(1, int(np.ceil(np.sqrt(n_planes))))
        nrows = int(np.ceil(n_planes / ncols))
        return nrows, ncols
    return n_planes, 1


def format_float(value: float) -> str:
    if not np.isfinite(value):
        return "nan"
    return f"{value:.4g}"


def plane_label(entry: dict) -> str:
    axis = int(entry.get("normal_axis", 0))
    coord = float(entry.get("normal_coord", np.nan))
    return f"{axis_labels[axis]}={format_float(coord)} m"


def absolute_ticks(abs_min: float, abs_max: float, spacing: float):
    if spacing <= 0.0:
        return None
    low, high = sorted((float(abs_min), float(abs_max)))
    start = np.ceil(low / spacing) * spacing
    stop = np.floor(high / spacing) * spacing
    if stop < start:
        return None
    return np.arange(start, stop + 0.5 * spacing, spacing)


def draw_structured_field(
    ax,
    coord_a,
    coord_b,
    values,
    *,
    cmap="viridis",
    vmin=None,
    vmax=None,
    norm=None,
    log_scale: bool = False,
):
    grid_a, grid_b = np.meshgrid(coord_a, coord_b, indexing="ij")
    field = np.array(values, dtype=float, copy=True)
    if log_scale:
        field[field <= 0.0] = np.nan

    kwargs = {"shading": "auto", "cmap": cmap}
    if norm is not None:
        kwargs["norm"] = norm
    else:
        kwargs["vmin"] = vmin
        kwargs["vmax"] = vmax
    return ax.pcolormesh(grid_a, grid_b, field, **kwargs)


def _iter_cell_point_ids(mesh):
    if hasattr(mesh, "cells"):
        cells = np.asarray(mesh.cells, dtype=np.int64)
        offset = 0
        while offset < cells.size:
            n_points = int(cells[offset])
            ids = cells[offset + 1 : offset + 1 + n_points]
            if n_points >= 3:
                yield ids
            offset += n_points + 1
        return

    if hasattr(mesh, "faces"):
        faces = np.asarray(mesh.faces, dtype=np.int64)
        offset = 0
        while offset < faces.size:
            n_points = int(faces[offset])
            ids = faces[offset + 1 : offset + 1 + n_points]
            if n_points >= 3:
                yield ids
            offset += n_points + 1


def draw_unstructured_plane_field(
    ax,
    plane,
    plane_name: str,
    values,
    *,
    cmap="viridis",
    vmin=None,
    vmax=None,
    norm=None,
):
    axis_a, axis_b, *_ = planes.get_plane_axes(plane_name)
    points = planes.get_plane_points(plane)
    values = read.to_numpy_array(values)

    polygons = []
    cell_values = []
    for point_ids in _iter_cell_point_ids(plane):
        point_values = values[point_ids]
        if np.all(np.isnan(point_values)):
            continue
        polygons.append(points[point_ids][:, (axis_a, axis_b)])
        cell_values.append(np.nanmean(point_values))

    if not polygons:
        return None

    kwargs = {
        "array": np.asarray(cell_values, dtype=float),
        "cmap": cmap,
        "edgecolors": "none",
        "linewidths": 0.0,
        "antialiased": False,
    }
    if norm is not None:
        kwargs["norm"] = norm

    collection = PolyCollection(polygons, **kwargs)
    if norm is None:
        collection.set_clim(vmin, vmax)
    ax.add_collection(collection)
    ax.autoscale_view()
    return collection


def plot_structured_field(
    ax,
    coord_a,
    coord_b,
    values,
    *,
    xlabel: str,
    ylabel: str,
    title: str | None = None,
    colorbar_label: str | None = None,
    cmap="viridis",
    vmin=None,
    vmax=None,
):
    mappable = draw_structured_field(ax, coord_a, coord_b, values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if title:
        ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    if colorbar_label:
        plt.colorbar(mappable, ax=ax, label=colorbar_label)
    return mappable


def _thin_grid(coord_a, coord_b, values, every: int):
    step = max(int(every), 1)
    return coord_a[::step], coord_b[::step], values[::step, ::step]


def plot_plane_field_colormap(
    ax,
    plane,
    plane_name: str,
    values,
    *,
    every: int = 1,
    title: str | None = None,
    colorbar_label: str | None = None,
    cmap="viridis",
):
    _, _, xlabel, ylabel, default_title = planes.get_plane_axes(plane_name)
    if getattr(plane, "n_cells", 0) > 0:
        mappable = draw_unstructured_plane_field(ax, plane, plane_name, values, cmap=cmap)
        if mappable is not None:
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.set_title(title or default_title)
            ax.set_aspect("equal", adjustable="box")
            if colorbar_label:
                plt.colorbar(mappable, ax=ax, label=colorbar_label)
            return mappable

    coord_a, coord_b, grid, counts = planes.structured_plane_field(plane, plane_name, values)
    grid[counts == 0] = np.nan
    coord_a, coord_b, grid = _thin_grid(coord_a, coord_b, grid, every)
    return plot_structured_field(
        ax,
        coord_a,
        coord_b,
        grid,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title or default_title,
        colorbar_label=colorbar_label,
        cmap=cmap,
    )


def plot_point_array_colormap(
    ax,
    plane,
    plane_name: str,
    array_name: str,
    *,
    every: int = 1,
    title: str | None = None,
    colorbar_label: str | None = None,
    cmap="viridis",
):
    from reference_repos.eddyson.src.eddyson.io import virtualfluids as read

    return plot_plane_field_colormap(
        ax,
        plane,
        plane_name,
        read.get_point_array(plane, array_name),
        every=every,
        title=title or array_name,
        colorbar_label=colorbar_label or array_name,
        cmap=cmap,
    )


def plot_velocity_plane_colormap(
    ax,
    plane,
    plane_name: str,
    *,
    every: int = 1,
    cmap="viridis",
    vmin=None,
    vmax=None,
    colorbar: bool = True,
):
    _, _, xlabel, ylabel, title = planes.get_plane_axes(plane_name)
    vx_name, vy_name, vz_name = read.get_velocity_component_names(plane)
    velocity_magnitude_points = physics.compute_velocity_magnitude(
        read.get_point_array(plane, vx_name),
        read.get_point_array(plane, vy_name),
        read.get_point_array(plane, vz_name),
    )
    if getattr(plane, "n_cells", 0) > 0:
        mappable = draw_unstructured_plane_field(
            ax,
            plane,
            plane_name,
            velocity_magnitude_points,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        if mappable is not None:
            ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
            ax.set_aspect("equal", adjustable="box")
            if colorbar:
                plt.colorbar(mappable, ax=ax, label="|u| [m/s]")
            return mappable

    coord_a, coord_b, velocity_magnitude = planes.velocity_magnitude_field(plane, plane_name)
    coord_a, coord_b, velocity_magnitude = _thin_grid(coord_a, coord_b, velocity_magnitude, every)
    return plot_structured_field(
        ax,
        coord_a,
        coord_b,
        velocity_magnitude,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        colorbar_label="|u| [m/s]" if colorbar else None,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )


def plot_wake_profiles(axes, profiles):
    for x_d, profile in profiles.items():
        axes[0].plot(*profile["y"], label=f"x/D = {x_d:g}")
        axes[1].plot(*profile["z"], label=f"x/D = {x_d:g}")
    axes[0].set(xlabel="(y - y0) / D", ylabel="vx / u_inf", title="Horizontal plane")
    axes[1].set(xlabel="(z - z0) / D", ylabel="vx / u_inf", title="Vertical plane")
    for ax in axes:
        ax.grid(True)
        ax.legend()


def draw_grouped_snapshot_panel(
    ax,
    entry: dict,
    *,
    vmin: float,
    vmax: float,
    cmap_name: str,
    norm,
    log_scale: bool,
    coord_a_limits: tuple[float, float],
    coord_b_limits: tuple[float, float],
    axis_tick_spacing: float,
    fontsize: float,
    show_xlabel: bool,
    show_ylabel: bool,
):
    mappable = draw_structured_field(
        ax,
        entry["coord_a"],
        entry["coord_b"],
        entry["values"],
        cmap=cmap_name,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        log_scale=log_scale,
    )
    ax.set_title(plane_label(entry), fontsize=float(fontsize), pad=2.0)

    x_min, x_max = sorted((float(coord_a_limits[0]), float(coord_a_limits[1])))
    y_min, y_max = sorted((float(coord_b_limits[0]), float(coord_b_limits[1])))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    if axis_tick_spacing > 0.0:
        xt = absolute_ticks(x_min, x_max, float(axis_tick_spacing))
        yt = absolute_ticks(y_min, y_max, float(axis_tick_spacing))
        if xt is not None and xt.size:
            ax.set_xticks(xt)
        if yt is not None and yt.size:
            ax.set_yticks(yt)

    if show_xlabel:
        ax.set_xlabel(f"{axis_labels[int(entry['axis_a'])]} [m]", fontsize=float(fontsize))
    else:
        ax.tick_params(axis="x", labelbottom=False)

    if show_ylabel:
        ax.set_ylabel(f"{axis_labels[int(entry['axis_b'])]} [m]", fontsize=float(fontsize))
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.tick_params(axis="both", labelsize=float(fontsize))
    ax.set_aspect("equal", adjustable="box")
    return mappable


def save_grouped_field_snapshot(task) -> str:
    (
        plane_kind,
        timestep,
        entries,
        output_file,
        style_path,
        vmin,
        vmax,
        cmap_name,
        colorbar_label,
        quantity_title,
        log_scale,
        axis_label_fmt,
        figwidth,
        fontsize,
        d_sub,
        d_title_cbar,
        cbar_width,
        cbar_height,
        cbar_n_ticks,
        axis_tick_spacing,
        scale_inch_per_meter,
        span_b,
        axes_left,
        axes_right,
        coord_a_min,
        coord_a_max,
        coord_b_min,
        coord_b_max,
    ) = task

    plt.style.use(style_path)
    plt.rcParams.update(
        {
            **settings.snapshot_rc_params,
            "font.size": float(fontsize),
            "axes.titlesize": float(fontsize),
            "axes.labelsize": float(fontsize),
            "xtick.labelsize": float(fontsize),
            "ytick.labelsize": float(fontsize),
            "figure.titlesize": float(fontsize),
        }
    )

    d_sub = max(0.0, float(d_sub))
    d_title_cbar = max(0.0, float(d_title_cbar))
    cbar_height = min(max(float(cbar_height), 0.01), 0.20)
    cbar_width = min(max(float(cbar_width), 0.10), 1.00)
    top_axes = min(max(0.97 - (2.0 * d_title_cbar + cbar_height), 0.55), 0.90)
    bottom_axes = max(0.07, min(0.22, 0.055 + 0.005 * float(fontsize)))

    entries = sorted(entries, key=lambda x: x["prefix"])
    nrows, ncols = group_layout(plane_kind, len(entries))
    fig_h = max(
        2.8,
        (max(float(span_b), 1e-9) * max(float(scale_inch_per_meter), 1e-9) * (nrows + max(nrows - 1, 0) * d_sub))
        / max(top_axes - bottom_axes, 0.2),
    )
    fig, axes = plt.subplots(nrows, ncols, figsize=(float(figwidth), fig_h), squeeze=False, facecolor="white")
    axes = list(axes.ravel())
    for ax in axes:
        ax.set_facecolor("white")
        ax.set_visible(False)

    use_log_scale = bool(log_scale)
    if np.isfinite(vmin) and np.isfinite(vmax) and np.isclose(vmin, vmax):
        if use_log_scale and vmin > 0.0:
            vmin, vmax = vmin / 10.0, vmax * 10.0
        else:
            eps = max(abs(vmin), 1.0) * 1e-9
            vmin, vmax = vmin - eps, vmax + eps
    norm = mcolors.LogNorm(vmin=float(vmin), vmax=float(vmax)) if use_log_scale else None

    mappable = None
    visible = {divmod(i, ncols) for i in range(len(entries))}
    for i, entry in enumerate(entries):
        ax = axes[i]
        ax.set_visible(True)
        row, col = divmod(i, ncols)
        show_xlabel = not any((r, col) in visible for r in range(row + 1, nrows))
        show_ylabel = not any((row, c) in visible for c in range(col))
        mappable = draw_grouped_snapshot_panel(
            ax,
            entry,
            vmin=vmin,
            vmax=vmax,
            cmap_name=cmap_name,
            norm=norm,
            log_scale=use_log_scale,
            coord_a_limits=(coord_a_min, coord_a_max),
            coord_b_limits=(coord_b_min, coord_b_max),
            axis_tick_spacing=float(axis_tick_spacing),
            fontsize=float(fontsize),
            show_xlabel=show_xlabel,
            show_ylabel=show_ylabel,
        )

    cbar_bottom = top_axes + d_title_cbar
    title_y = cbar_bottom + cbar_height + d_title_cbar
    fig.suptitle(f"{plane_kind} {quantity_title}, timestep={int(timestep)}", y=title_y, fontsize=float(fontsize))
    fig.subplots_adjust(
        left=float(axes_left),
        right=float(axes_right),
        bottom=bottom_axes,
        top=top_axes,
        wspace=d_sub,
        hspace=d_sub,
    )

    cax = fig.add_axes([0.5 * (1.0 - cbar_width), cbar_bottom, cbar_width, cbar_height])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")

    tick_count = max(int(cbar_n_ticks), 2)
    ticks = np.geomspace(float(vmin), float(vmax), tick_count) if use_log_scale else np.linspace(float(vmin), float(vmax), tick_count)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2e}" for t in ticks] if use_log_scale else [f"{t:.4g}" for t in ticks])
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label(
        axis_label_fmt % axis_labels[int(entries[0].get("normal_axis", 0))] if axis_label_fmt else colorbar_label,
        fontsize=float(fontsize),
    )
    cbar.ax.tick_params(labelsize=float(fontsize))

    fig.savefig(output_file, dpi=200, facecolor="white", edgecolor="white", transparent=False)
    plt.close(fig)
    return str(output_file)


def draw_comparison(solver_fields, cmap, edges, label, output_stem, notes=None, *,
                    solver_labels, unavailable_label, axis_labels,
                    xlim_d, ylim_d, subplot_aspect, subplot_gap, note_font_size):
    """Render three panels with one scale, including explicit unavailable panels."""
    norm = mcolors.BoundaryNorm(edges, cmap.N)
    fig, axes = plt.subplots(1, 3, squeeze=False, layout='none')
    notes = notes or ('', '', '')
    for ax, entries, solver, note in zip(axes[0], solver_fields,
                                        solver_labels, notes):
        entries = [(a, b, v) for a, b, v in entries if np.isfinite(v).any()]
        ax.set_facecolor('white')
        for a, b, values in entries:
            draw_structured_field(ax, a, b, values, cmap=cmap, norm=norm).set_rasterized(True)
        if not entries:
            ax.text(.5, .5, unavailable_label, ha='center', va='center',
                    transform=ax.transAxes, fontsize=settings.font_size)
        elif note:
            ax.text(.03, .03, note, transform=ax.transAxes, fontsize=note_font_size,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1))
        ax.set(xlim=xlim_d, ylim=ylim_d,
               xlabel=axis_labels[0], ylabel=axis_labels[1])
        ax.set_aspect('equal', adjustable='box')
        ax.grid(False)
        ax.text(.03, .96, solver, transform=ax.transAxes, va='top',
                bbox=dict(facecolor='white', edgecolor='none', pad=1))
    for ax in axes[0, 1:]:
        ax.set_ylabel('')
        ax.tick_params(labelleft=False)
    layout_comparison(fig, axes, ScalarMappable(norm=norm, cmap=cmap), settings=settings,
                      figure_width=settings.text_width, subplot_aspect=subplot_aspect,
                      subplot_height=None, subplot_gap=subplot_gap,
                      edges=edges, label=label, coordinate_labels=True)
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png',):
        fig.savefig(output_stem.with_suffix(f'.{extension}'), bbox_inches=None)
    return fig
