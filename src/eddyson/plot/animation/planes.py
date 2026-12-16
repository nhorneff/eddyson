"""Plane-series processing, snapshot jobs and animation orchestration."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import re
from typing import Callable

import numpy as np
import matplotlib as mpl

try:
    import tol_colors  # Register the optional discrete colormaps.
except ImportError:
    tol_colors = None

from reference_repos.eddyson.src.eddyson.plot import settings as settings
from reference_repos.eddyson.src.eddyson.plot.colors import fixed_velocity_range
from reference_repos.eddyson.src.eddyson.flow import fields as physics
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read
from reference_repos.eddyson.src.eddyson.io.virtualfluids import _load_plane_group
from reference_repos.eddyson.src.eddyson.plot import fields as plotting
from reference_repos.eddyson.src.eddyson.plot.animation.gif import _build_gif_durations_ms, _create_gif_worker

_snapshot_pattern = re.compile(r"^(?P<plane_kind>.+)_t(?P<timestep>\d+)_(?P<file_tag>.+)\.png$")


def _compute_vorticity(center_plane: dict):
    coord_a = read.to_numpy_array(center_plane["coord_a"])
    coord_b = read.to_numpy_array(center_plane["coord_b"])
    if coord_a.size < 2 or coord_b.size < 2:
        return None

    plane_kind = str(center_plane["plane_kind"])
    omega = physics.compute_normal_vorticity(
        plane_kind=plane_kind,
        coord_a=coord_a,
        coord_b=coord_b,
        vx=center_plane["vx2d"],
        vy=center_plane["vy2d"],
        vz=center_plane["vz2d"],
    )

    return {
        "plane_kind": plane_kind,
        "prefix": center_plane["prefix"],
        "timestep": center_plane["timestep"],
        "axis_a": center_plane["axis_a"],
        "axis_b": center_plane["axis_b"],
        "normal_axis": plotting.plane_normal_axis[plane_kind],
        "normal_coord": center_plane.get("normal_coord"),
        "coord_a": coord_a,
        "coord_b": coord_b,
        "omega_n": read.to_numpy_array(omega),
    }


def _save_grouped_snapshot_worker(task) -> str:
    return plotting.save_grouped_field_snapshot(task)


class animation_pipeline:
    def __init__(self, *, colormaps=None, fallback_colormaps=None) -> None:
        self._quantity_enabled = {
            "velocity": True,
            "pressure": True,
            "tke": True,
            "vorticity": True,
        }
        self._quantity_specs = {
            "velocity": {
                "value_key": "u_mag",
                "colorbar_label": "velocity magnitude |u| [m/s]",
                "quantity_title": "Velocity Magnitude",
                "file_tag": "u_mag",
                "symmetric": False,
                "log_scale": False,
                "axis_label_fmt": None,
            },
            "pressure": {
                "value_key": "p",
                "colorbar_label": "pressure p [Pa]",
                "quantity_title": "Pressure",
                "file_tag": "p",
                "symmetric": "auto",
                "log_scale": False,
                "axis_label_fmt": None,
            },
            "tke": {
                "value_key": "tke",
                "colorbar_label": "turbulent kinetic energy k [m^2/s^2]",
                "quantity_title": "TKE",
                "file_tag": "tke",
                "symmetric": False,
                "log_scale": True,
                "axis_label_fmt": None,
            },
            "vorticity": {
                "value_key": "omega_n",
                "colorbar_label": "normal vorticity [1/s]",
                "quantity_title": "Normal Vorticity",
                "file_tag": "omega_n",
                "symmetric": True,
                "log_scale": False,
                "axis_label_fmt": "normal vorticity omega_%s [1/s]",
            },
        }
        self._set_colormaps(colormaps, fallback_colormaps)
        self._max_workers = max(1, os.cpu_count() or 1)
        self._frame_duration_ms = 80
        self._min_frame_ms = 34
        self._log_fn: Callable[[str], None] = print

    def _set_colormaps(self, colormaps, fallback_colormaps):
        """Use caller palettes, falling back to Matplotlib's default when omitted."""
        colormaps, fallback_colormaps = colormaps or {}, fallback_colormaps or {}
        for quantity, spec in self._quantity_specs.items():
            kind = 'diverging' if quantity in ('pressure', 'vorticity') else 'velocity'
            cmap = colormaps.get(kind, mpl.rcParams['image.cmap'])
            spec['cmap'] = cmap if cmap in mpl.colormaps else fallback_colormaps[cmap]

    def _log(self, text: str) -> None:
        self._log_fn(str(text))

    def init(
        self,
        flag_vmag: bool,
        flag_omega: bool,
        flag_tke: bool,
        flag_p: bool,
        *,
        max_workers: int | None = None,
        frame_duration_ms: int | None = None,
        min_frame_ms: int | None = None,
        log: Callable[[str], None] | None = None,
        colormaps: dict | None = None,
        fallback_colormaps: dict | None = None,
    ) -> None:
        if colormaps is not None:
            self._set_colormaps(colormaps, fallback_colormaps)
        self._quantity_enabled = {
            "velocity": bool(flag_vmag),
            "pressure": bool(flag_p),
            "tke": bool(flag_tke),
            "vorticity": bool(flag_omega),
        }
        if max_workers is not None:
            self._max_workers = max(1, int(max_workers))
        if frame_duration_ms is not None:
            self._frame_duration_ms = max(1, int(frame_duration_ms))
        if min_frame_ms is not None:
            self._min_frame_ms = max(1, int(min_frame_ms))
        if log is not None:
            self._log_fn = log

        enabled = [name for name, active in self._quantity_enabled.items() if active]
        self._log(f"Postprocessing: enabled quantities = {enabled if enabled else 'none'}")

    def _compute_flowvars_from_plane_probes(self, plane_folder: Path) -> dict:
        plane_folder = Path(plane_folder)
        plane_kind = plane_folder.name
        out = {
            "plane_kind": plane_kind,
            "center_plane_data": [],
            "vorticity_plane_data": [],
            "pressure_kinds": [],
        }

        if plane_kind not in plotting.plane_axes:
            self._log(f"Postprocessing: skipping unsupported plane folder '{plane_folder}'.")
            return out

        if not plane_folder.exists():
            self._log(f"Postprocessing: skipping '{plane_folder}' because it does not exist.")
            return out

        groups = defaultdict(list)
        for binary_file in sorted(plane_folder.rglob("*_bin_lev_*_ID_*_Part_*_t_*.vtk.bin.vtu")):
            info = read.parse_binary_file_name(binary_file.name)
            if info is None:
                continue
            prefix, offset = read.split_plane_prefix(info["prefix"], minus_suffix="__m1", plus_suffix="__p1")
            if offset == 0:
                groups[(plane_kind, prefix, info["t"])].append((binary_file, info))

        if not groups:
            self._log(f"Postprocessing: no probe files found in '{plane_folder}', skipping.")
            return out

        tasks = [
            (
                kind,
                prefix,
                timestep,
                files,
                self._quantity_enabled["velocity"],
                self._quantity_enabled["pressure"],
                self._quantity_enabled["tke"],
            )
            for (kind, prefix, timestep), files in sorted(groups.items())
        ]

        centers = {}
        with ProcessPoolExecutor(max_workers=max(1, int(self._max_workers))) as pool:
            futures = [pool.submit(_load_plane_group, task) for task in tasks]
            for future in as_completed(futures):
                key, data = future.result()
                if data is not None:
                    centers[key] = data

        out["center_plane_data"] = [centers[key] for key in sorted(centers)]

        pressure_kinds = sorted(
            {
                kind
                for data in out["center_plane_data"]
                for kind in data.get("pressure_kinds", [])
                if kind is not None
            }
        )
        out["pressure_kinds"] = pressure_kinds
        if self._quantity_enabled["pressure"] and pressure_kinds:
            self._log(f"Postprocessing: detected pressure sources for {plane_kind}: {pressure_kinds}")
            if any(kind != "pressure" for kind in pressure_kinds):
                self._log(
                    "Postprocessing: pressure snapshots use SI pressure fields only; "
                    "probe groups with rho-only pressure source are skipped."
                )

        if not self._quantity_enabled["vorticity"] or not centers:
            return out

        vorticity_tasks = [centers[key] for key in sorted(centers)]
        with ProcessPoolExecutor(max_workers=max(1, int(self._max_workers))) as pool:
            futures = [pool.submit(_compute_vorticity, task) for task in vorticity_tasks]
            for future in as_completed(futures):
                data = future.result()
                if data is not None:
                    out["vorticity_plane_data"].append(data)

        out["vorticity_plane_data"] = sorted(
            out["vorticity_plane_data"],
            key=lambda item: (str(item["plane_kind"]), int(item["timestep"]), str(item["prefix"])),
        )
        self._log(
            "Postprocessing: finished calculating normal-vorticity fields "
            f"for {plane_kind} ({len(out['vorticity_plane_data'])} valid)."
        )
        return out

    def compute_flowvars(self, raw_folder: Path) -> dict[str, list[dict]]:
        raw_folder = Path(raw_folder)
        plane_folders = [folder for folder in (raw_folder / "xplane", raw_folder / "yplane", raw_folder / "zplane") if folder.exists()]

        out = {"velocity": [], "pressure": [], "tke": [], "vorticity": []}
        if not plane_folders:
            self._log(f"Postprocessing: no plane folders found in '{raw_folder}'.")
            return out

        self._log(f"Postprocessing: using up to {self._max_workers} workers for flowvar computation.")

        for plane_folder in plane_folders:
            plane_data = self._compute_flowvars_from_plane_probes(plane_folder)
            center_plane_data = list(plane_data.get("center_plane_data", []))

            if self._quantity_enabled["velocity"]:
                out["velocity"].extend([entry for entry in center_plane_data if entry.get("u_mag") is not None])
            if self._quantity_enabled["pressure"]:
                out["pressure"].extend([entry for entry in center_plane_data if entry.get("p") is not None])
            if self._quantity_enabled["tke"]:
                out["tke"].extend([entry for entry in center_plane_data if entry.get("tke") is not None])
            if self._quantity_enabled["vorticity"]:
                out["vorticity"].extend(plane_data.get("vorticity_plane_data", []))

        return out

    def _create_snapshots_from_flowvars(
        self,
        flowvars_data: list[dict],
        snapshot_folder: Path,
        *,
        quantity: str,
    ) -> bool:
        if quantity not in self._quantity_specs:
            raise ValueError(f"Unsupported quantity '{quantity}'. Supported: {sorted(self._quantity_specs)}")

        snapshot_folder = Path(snapshot_folder)
        snapshot_folder.mkdir(parents=True, exist_ok=True)

        spec = self._quantity_specs[quantity]
        self._log(f"Postprocessing: {quantity} colormap = '{spec['cmap']}'.")

        grouped = defaultdict(list)
        for d in flowvars_data:
            if d.get(spec["value_key"]) is not None:
                grouped[(d["plane_kind"], int(d["timestep"]))].append(d)

        if not grouped:
            self._log(f"Postprocessing: no '{quantity}' flowvar data found, skipping snapshot creation in '{snapshot_folder}'.")
            return False

        ranges = {}
        for plane_kind in sorted({kind for kind, _ in grouped}):
            vals = [read.to_numpy_array(f[spec["value_key"]])
                    for (kind, _), frames in grouped.items() if kind == plane_kind for f in frames]
            if spec.get("log_scale", False):
                vals = [v[np.isfinite(v) & (v > 0.0)] for v in vals if np.any(np.isfinite(v) & (v > 0.0))]
            else:
                vals = [v[np.isfinite(v)] for v in vals if np.any(np.isfinite(v))]
            if not vals:
                continue
            if quantity == "velocity":
                ranges[plane_kind] = fixed_velocity_range(vals)
                continue

            lo = min(float(np.min(v)) for v in vals)
            hi = max(float(np.max(v)) for v in vals)
            symmetric = spec.get("symmetric", False)
            if symmetric is True or (symmetric == "auto" and lo < 0.0 < hi):
                lim = max(abs(lo), abs(hi))
                ranges[plane_kind] = (-lim, lim)
            else:
                ranges[plane_kind] = (lo, hi)

        if not ranges:
            self._log(f"Postprocessing: no finite '{quantity}' values found, skipping snapshot creation in '{snapshot_folder}'.")
            return False

        for plane_kind, (vmin, vmax) in sorted(ranges.items()):
            self._log(
                f"Postprocessing: fixed {spec['file_tag']} color range for {plane_kind}: vmin={vmin:.6g}, vmax={vmax:.6g}"
            )

        style_path = settings.style
        figwidth = float(settings.text_width * 0.8)
        fontsize = float(settings.font_size)
        d_sub = float(settings.distance_subfigures)
        d_title_cbar = float(settings.distance_title_colorbar)
        cbar_width = float(settings.colorbar_width)
        cbar_height = float(settings.colorbar_height)
        cbar_n_ticks = int(settings.colorbar_n_ticks)
        axis_tick_spacing = float(settings.axis_tick_spacing)

        min_side_margin = max(0.08, min(0.20, 0.055 + 0.005 * fontsize))
        max_axes_width_frac = max(1.0 - 2.0 * min_side_margin, 0.2)

        geom = {}
        for plane_kind in sorted({k for k, _ in grouped}):
            frames = [f for (k, _), lst in grouped.items() if k == plane_kind for f in lst]
            coord_a_min = min(float(np.nanmin(read.to_numpy_array(f["coord_a"]))) for f in frames)
            coord_a_max = max(float(np.nanmax(read.to_numpy_array(f["coord_a"]))) for f in frames)
            coord_b_min = min(float(np.nanmin(read.to_numpy_array(f["coord_b"]))) for f in frames)
            coord_b_max = max(float(np.nanmax(read.to_numpy_array(f["coord_b"]))) for f in frames)
            span_a = max(coord_a_max - coord_a_min, 1e-9)
            span_b = max(coord_b_max - coord_b_min, 1e-9)
            n_panels = max(len(lst) for (k, _), lst in grouped.items() if k == plane_kind)
            _, ncols = plotting.group_layout(plane_kind, n_panels)
            width_factor = ncols + max(ncols - 1, 0) * max(0.0, d_sub)
            geom[plane_kind] = {
                "coord_a_min": coord_a_min,
                "coord_a_max": coord_a_max,
                "coord_b_min": coord_b_min,
                "coord_b_max": coord_b_max,
                "span_b": span_b,
                "max_scale": (figwidth * max_axes_width_frac) / max(span_a * width_factor, 1e-12),
                "width_factor": width_factor,
                "span_a": span_a,
            }

        global_scale = min(g["max_scale"] for g in geom.values() if np.isfinite(g["max_scale"]) and g["max_scale"] > 0.0)
        self._log(
            f"Postprocessing: fixed geometric scale across plane types at {global_scale:.6g} inch/m for FIGWIDTH={figwidth:.3f} in."
        )

        for plane_kind, g in geom.items():
            width_frac = min(max((g["span_a"] * g["width_factor"] * global_scale) / figwidth, 0.05), max_axes_width_frac)
            extra = max_axes_width_frac - width_frac
            g["axes_left"] = min_side_margin + 0.5 * extra
            g["axes_right"] = 1.0 - (min_side_margin + 0.5 * extra)

        tasks = []
        for (plane_kind, timestep), frames in sorted(grouped.items()):
            if plane_kind not in ranges:
                continue
            g = geom[plane_kind]
            entries = [
                {
                    "prefix": f["prefix"],
                    "coord_a": f["coord_a"],
                    "coord_b": f["coord_b"],
                    "axis_a": f["axis_a"],
                    "axis_b": f["axis_b"],
                    "normal_axis": f.get("normal_axis"),
                    "normal_coord": f.get("normal_coord"),
                    "values": f[spec["value_key"]],
                }
                for f in sorted(frames, key=lambda x: x["prefix"])
            ]
            tasks.append(
                (
                    plane_kind,
                    int(timestep),
                    entries,
                    snapshot_folder / f"{plane_kind}_t{timestep}_{spec['file_tag']}.png",
                    style_path,
                    *ranges[plane_kind],
                    spec["cmap"],
                    spec["colorbar_label"],
                    spec["quantity_title"],
                    bool(spec.get("log_scale", False)),
                    spec["axis_label_fmt"],
                    figwidth,
                    fontsize,
                    d_sub,
                    d_title_cbar,
                    cbar_width,
                    cbar_height,
                    cbar_n_ticks,
                    axis_tick_spacing,
                    global_scale,
                    g["span_b"],
                    g["axes_left"],
                    g["axes_right"],
                    g["coord_a_min"],
                    g["coord_a_max"],
                    g["coord_b_min"],
                    g["coord_b_max"],
                )
            )

        with ProcessPoolExecutor(max_workers=max(1, int(self._max_workers))) as pool:
            futures = [pool.submit(_save_grouped_snapshot_worker, task) for task in tasks]
            for future in as_completed(futures):
                self._log(f"Postprocessing: wrote '{future.result()}'.")

        return True

    def compute_snapshots(self, snapshot_folder: Path, flowvars_data: dict[str, list[dict]]) -> dict[str, bool]:
        snapshot_folder = Path(snapshot_folder)
        snapshot_folder.mkdir(parents=True, exist_ok=True)

        created = {}
        for quantity, enabled in self._quantity_enabled.items():
            if not enabled:
                self._log(f"Postprocessing: {quantity} plotting disabled by configuration flag.")
                created[quantity] = False
                continue
            created[quantity] = self._create_snapshots_from_flowvars(
                flowvars_data=flowvars_data.get(quantity, []),
                snapshot_folder=snapshot_folder,
                quantity=quantity,
            )
        return created

    def create_gif_from_snapshots(
        self,
        snapshot_folder: Path,
        gif_folder: Path,
        *,
        frame_interval_s: float | None = None,
        playback_speed_factor: float | None = None,
    ) -> list[Path]:
        """Create GIF files from timestep-tagged snapshot PNGs.

        Parameters
        ----------
        snapshot_folder:
            Folder containing PNG snapshots named as
            ``<plane_kind>_t<timestep>_<file_tag>.png``.
        gif_folder:
            Output folder for the generated GIF files.
        frame_interval_s:
            Optional physical time interval, in seconds, between two
            consecutive written snapshots. When this is given, GIF frame
            durations are chosen so that the animation represents physical
            realtime. If timestep numbers contain gaps, those gaps are shown
            with proportionally longer frame durations. If omitted, the
            pipeline's default visual frame duration is used instead.
        playback_speed_factor:
            Optional multiplier for the physical playback speed. This is only
            valid together with ``frame_interval_s``. A factor of ``1.0`` means
            realtime, ``2.0`` plays twice as fast, and ``0.5`` plays at half
            physical speed.
        """
        snapshot_folder = Path(snapshot_folder)
        gif_folder = Path(gif_folder)
        gif_folder.mkdir(parents=True, exist_ok=True)

        effective_frame_interval_s = frame_interval_s
        if playback_speed_factor is not None:
            if frame_interval_s is None or float(frame_interval_s) <= 0.0:
                raise ValueError("playback_speed_factor requires a positive frame_interval_s.")
            if float(playback_speed_factor) <= 0.0:
                raise ValueError("playback_speed_factor must be positive.")
            effective_frame_interval_s = float(frame_interval_s) / float(playback_speed_factor)

        grouped = defaultdict(list)
        for png in sorted(snapshot_folder.glob("*.png")):
            match = _snapshot_pattern.match(png.name)
            if not match:
                continue
            data = match.groupdict()
            grouped[(data["plane_kind"], data["file_tag"])].append((int(data["timestep"]), png))

        tasks = []
        for (plane_kind, file_tag), frames in sorted(grouped.items()):
            if len(frames) <= 1:
                continue
            frames = sorted(frames, key=lambda x: x[0])
            timesteps = [int(timestep) for timestep, _ in frames]
            frame_paths = [path for _, path in frames]
            durations = _build_gif_durations_ms(
                timesteps,
                frame_interval_s=effective_frame_interval_s,
                default_frame_duration_ms=self._frame_duration_ms,
                min_frame_ms=self._min_frame_ms,
            )
            tasks.append((frame_paths, gif_folder / f"{plane_kind}_{file_tag}.gif", durations))

        if not tasks:
            self._log(f"Postprocessing: no snapshot sequences found in '{snapshot_folder}', skipping GIF creation.")
            return []

        out = []
        with ProcessPoolExecutor(max_workers=max(1, int(self._max_workers))) as pool:
            futures = [pool.submit(_create_gif_worker, task) for task in tasks]
            for future in as_completed(futures):
                path = Path(future.result())
                out.append(path)
                self._log(f"Postprocessing: wrote '{path}'.")
        return sorted(out)


_pipeline = animation_pipeline()


def init(
    flag_vmag: bool,
    flag_omega: bool,
    flag_tke: bool,
    flag_p: bool,
    *,
    max_workers: int | None = None,
    frame_duration_ms: int | None = None,
    min_frame_ms: int | None = None,
    log: Callable[[str], None] | None = None,
    colormaps: dict | None = None,
    fallback_colormaps: dict | None = None,
) -> None:
    _pipeline.init(
        flag_vmag=flag_vmag,
        flag_omega=flag_omega,
        flag_tke=flag_tke,
        flag_p=flag_p,
        max_workers=max_workers,
        frame_duration_ms=frame_duration_ms,
        min_frame_ms=min_frame_ms,
        log=log,
        colormaps=colormaps,
        fallback_colormaps=fallback_colormaps,
    )


def compute_flowvars(raw_folder: Path) -> dict[str, list[dict]]:
    return _pipeline.compute_flowvars(raw_folder)


def compute_snapshots(snapshot_folder: Path, flowvars_data: dict[str, list[dict]]) -> dict[str, bool]:
    return _pipeline.compute_snapshots(snapshot_folder, flowvars_data)


def create_gif_from_snapshots(
    snapshot_folder: Path,
    gif_folder: Path,
    *,
    frame_interval_s: float | None = None,
    playback_speed_factor: float | None = None,
) -> list[Path]:
    """Create GIF files from timestep-tagged snapshot PNGs.

    ``frame_interval_s`` is the physical time interval in seconds between two
    consecutive written snapshots. When it is provided, GIF frame durations
    reflect that physical interval, so ``playback_speed_factor=1.0`` gives
    realtime playback. ``playback_speed_factor=2.0`` doubles the physical speed,
    and ``playback_speed_factor=0.5`` produces half-speed slow motion. The
    speed factor is only allowed when ``frame_interval_s`` is given.
    """
    return _pipeline.create_gif_from_snapshots(
        snapshot_folder,
        gif_folder,
        frame_interval_s=frame_interval_s,
        playback_speed_factor=playback_speed_factor,
    )
