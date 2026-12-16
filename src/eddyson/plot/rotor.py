"""Rotating-rotor flow surfaces, compact caches, and fixed-camera frames.

Geometry and rendering options are supplied by the caller. Native actuator
and simulation.json keys retain their file-format spelling.
"""

from reference_repos.eddyson.src.eddyson.io.json import read_json, write_json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.performance.workers import available_cpu_workers
from reference_repos.eddyson.src.eddyson.io.virtualfluids import read_snapshot as load_velocity_field
from reference_repos.eddyson.src.eddyson.flow.fields import compute_qcriterion_field
from reference_repos.eddyson.src.eddyson.plot.animation.layout import image_gif_figure, plane_gif_figure, save_gif_frame
from reference_repos.eddyson.src.eddyson.plot.colors import fixed_velocity_range, velocity_colormap
from reference_repos.eddyson.src.eddyson.plot import settings as plot_settings

def synchronized_snapshots(runs, stride=1):
    """Align final windows in physical seconds before each simulation ends.

    Use the finest saved cadence and nearest snapshots for the slower series.
    Frame timing therefore preserves the relative rotor speeds across TSRs.
    """
    if stride < 1 or int(stride) != stride:
        raise ValueError("stride must be a positive integer")
    relative_times = []
    for run in runs:
        metadata = run["metadata"]
        steps = np.asarray(list(run["snapshots"]))
        relative_times.append((steps - metadata["end_step"]) * metadata["timestep"])
    start = max(times[0] for times in relative_times)
    end = min(times[-1] for times in relative_times)
    interval = min(np.min(np.diff(times)) for times in relative_times) * stride
    if end - start < interval:
        raise ValueError("The saved final flow-field windows do not overlap for two frames")
    times = np.arange(start, end + interval * 1e-6, interval)
    selected = []
    for run, available in zip(runs, relative_times):
        upper = np.searchsorted(available, times).clip(1, len(available) - 1)
        indices = np.where(times - available[upper - 1] <= available[upper] - times, upper - 1, upper)
        selected.append(np.asarray(list(run["snapshots"]))[indices])
    return times, np.asarray(selected).T

def snapshot_azimuth(directory, step):
    """Read a native blade phase, interpolating when load/field cadences differ."""
    path = Path(directory) / "loads" / f"ALM_ID_0_t_{step}.bin.vtu"
    correction = 0.0
    if not path.is_file():
        files = list((Path(directory) / "loads").glob("ALM_ID_0_t_*.bin.vtu"))
        if step > 0:
            files = [file for file in files if "_t_0." not in file.name] or files
        if not files:
            raise FileNotFoundError(f"No native actuator phases in {directory}")
        path = min(files, key=lambda file: abs(int(file.name.split("_t_")[1].split(".")[0]) - step))
        saved_step = int(path.name.split("_t_")[1].split(".")[0])
        metadata = read_json(Path(directory) / "simulation.json")
        metadata = {"timestep": metadata["deltaT"], "omega": metadata["omega"]}
        correction = np.rad2deg((step - saved_step) * metadata["timestep"] * metadata["omega"])
    mesh = pv.read(path)
    return (float(mesh.point_data["azimuthDeg"][0]) + correction) % 360

def synchronized_azimuth(run, step, relative_time):
    """Interpolate constant-speed rotor motion onto the shared Q timeline.

    Slower TSRs reuse nearest volume snapshots. Their STL motion still advances
    smoothly at every frame, anchored to the saved native actuator angle.
    """
    metadata = run["metadata"]
    snapshot_time = (step - metadata["end_step"]) * metadata["timestep"]
    correction = np.rad2deg(metadata["omega"] * (relative_time - snapshot_time))
    return (snapshot_azimuth(run["directory"], step) + correction) % 360

def velocity_slice(field, center, diameter, axis, offset=0.0):
    """Cut the exact physical plane, interpolate velocity, then compute speed."""
    origin = np.asarray(center, dtype=float).copy()
    origin[axis] += offset * diameter
    bounds = field.bounds[2 * axis:2 * axis + 2]
    if not bounds[0] < origin[axis] < bounds[1]:
        raise ValueError(f"Requested axis-{axis} plane at {origin[axis]:g} m is outside finest volume {bounds}")
    normal = np.eye(3)[axis]
    plane = field.slice(normal=normal, origin=origin).triangulate()
    if plane.n_cells == 0:
        raise ValueError(f"No finest-level cells intersect axis-{axis} plane at {origin[axis]:g} m")
    plane.points = (plane.points - center) / diameter
    plane["velocity_magnitude"] = np.linalg.norm(plane["velocity"], axis=1)
    return plane

def gif_velocity_range(runs, steps, options, quantity, *, reference_velocity=0.0, sample_count=5):
    """Fix one range from evenly spaced displayed snapshots of every compared run.

    Read at most five snapshots per run by default, one at a time. Q GIFs use
    surface speeds; velocity GIFs use their four displayed slices. Compact caches
    and retained volumes use the same extraction functions as frame rendering.
    """
    steps = np.asarray(steps)
    if quantity not in ("qcriterion", "velocity") or sample_count < 1:
        raise ValueError("Choose qcriterion or velocity and a positive sample count")
    if steps.ndim != 2 or steps.shape[1] != len(runs) or not len(steps):
        raise ValueError("Provide nonempty snapshot steps with one column per run")

    def samples():
        for run, column in zip(runs, steps.T):
            available = np.unique(column)
            indices = np.linspace(0, len(available) - 1, min(sample_count, len(available))).round().astype(int)
            for step in available[indices]:
                paths = run["snapshots"][int(step)]
                cached = Path(paths[0]).suffix == ".vtm"
                if cached:
                    dataset = pv.read(paths[0])
                    keys = ("qcriterion",) if quantity == "qcriterion" else ("z_midplane", "x_0", "x_1", "x_2")
                    blocks = [dataset[key] for key in keys]
                else:
                    field = load_velocity_field(paths)
                    geometry = run["geometry"]
                    blocks = ([qcriterion_surface(field, geometry, options, spacing=run["spacing"])]
                              if quantity == "qcriterion" else
                              [velocity_slice(field, geometry["center"], 2 * geometry["radius"], 2)] +
                              [velocity_slice(field, geometry["center"], 2 * geometry["radius"], 0, offset)
                               for offset in options["downstream_positions"]])
                for block in blocks:
                    if block is not None and block.n_points:
                        yield block["velocity_magnitude"]
                del blocks
                if cached:
                    del dataset
                else:
                    del field

    return fixed_velocity_range(samples(), reference_velocity=reference_velocity)


def render_surface(surface, geometry, options):
    """Runner-style off-screen rendering with one fixed, parallel camera."""
    center = np.array([np.mean(options[axis]) for axis in ("x_limits", "y_limits", "z_limits")])
    offset = np.asarray(options["camera_offset"])
    plotter = pv.Plotter(off_screen=True, window_size=options["image_size"])
    try:
        plotter.set_background("white")
        if surface.n_points:
            plotter.add_mesh(surface, scalars="velocity_magnitude", cmap=velocity_colormap,
                             clim=options["velocity_range"], smooth_shading=True, show_scalar_bar=False)
        # A stationary rotor envelope supplies a consistent spatial reference.
        half_height = geometry["height"] / (4 * geometry["radius"])
        angles = np.linspace(0, 2 * np.pi, 101)
        for z in [-half_height, half_height]:
            ring = np.column_stack([0.5 * np.cos(angles), 0.5 * np.sin(angles), np.full_like(angles, z)])
            plotter.add_lines(ring, connected=True, color="gray", width=1)
        plotter.camera_position = [center + offset, center, (0, 0, 1)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = options["camera_half_height"]
        plotter.reset_camera_clipping_range()
        return plotter.screenshot(return_img=True)
    finally:
        plotter.close()

def plot_velocity_frame(field, geometry, options, output_file, time, planes=None):
    """One spanning z-midplane above three x-planes at rotor-relative offsets."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.tri import Triangulation
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.ticker import MaxNLocator

    diameter = 2 * geometry["radius"]
    center = np.asarray(geometry["center"])
    if planes is None:
        planes = [velocity_slice(field, center, diameter, 2)]
        planes += [velocity_slice(field, center, diameter, 0, offset) for offset in options["downstream_positions"]]
    fig, axes, colorbar = plane_gif_figure(*(np.ptp(options[key]) for key in ("x_limits", "y_limits", "z_limits")), width=options.get("width"))
    try:
        norm = Normalize(*options["velocity_range"])
        for index, (ax, plane) in enumerate(zip(axes, planes)):
            horizontal = 0 if index == 0 else 1
            vertical = 1 if index == 0 else 2
            triangles = plane.faces.reshape(-1, 4)[:, 1:]
            triangulation = Triangulation(plane.points[:, horizontal], plane.points[:, vertical], triangles)
            ax.tripcolor(triangulation, plane["velocity_magnitude"], shading="gouraud",
                         cmap=velocity_colormap, norm=norm, rasterized=True)
            ax.set(xlim=options["x_limits"] if index == 0 else options["y_limits"],
                   ylim=options["y_limits"] if index == 0 else options["z_limits"],
                   xlabel="x/D" if index == 0 else "y/D", ylabel="y/D" if index == 0 else "z/D",
                   title="z/D = 0" if index == 0 else f"x/D = {options['downstream_positions'][index - 1]:g}")
            ax.set_aspect("equal")
            ax.xaxis.set_major_locator(MaxNLocator(4 if index == 0 else 3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            if index > 1:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            if index == 0:
                ax.add_patch(Circle((0, 0), 0.5, fill=False, edgecolor="gray", linewidth=0.7))
            elif index == 1:
                height = geometry["height"] / diameter
                ax.add_patch(Rectangle((-0.5, -height / 2), 1, height, fill=False, edgecolor="gray", linewidth=0.7))
        fig.colorbar(ScalarMappable(norm=norm, cmap=velocity_colormap), cax=colorbar,
                     ticks=np.linspace(*options["velocity_range"], plot_settings.gif_colorbar_ticks), label=r"$|u|$ [m/s]")
        save_gif_frame(fig, output_file, options)
    finally:
        plt.close(fig)
    return output_file

def qcriterion_surface(field, geometry, options, *, spacing):
    """Preserve native derivatives inside the plot region with a two-cell halo."""
    diameter = 2 * geometry["radius"]
    center = np.asarray(geometry["center"])
    bounds = np.asarray([options[key] for key in ("x_limits", "y_limits", "z_limits")]) * diameter + center[:, None]
    halo = 2 * spacing
    points = np.asarray(field.points)
    mask = np.all((points >= bounds[:, 0] - halo) & (points <= bounds[:, 1] + halo), axis=1)
    cropped = field.extract_points(mask, adjacent_cells=True)
    q_field = compute_qcriterion_field(cropped)
    q_field = q_field.clip_box(bounds.ravel(), invert=False, crinkle=True)
    surface = q_field.contour([options["q_criterion"]], scalars="qcriterion")
    surface.points = (surface.points - center) / diameter
    return surface

def cache_snapshot(directory, step, geometry, options, *, level, spacing, prefix, retain_fields=True):
    """Save compact surfaces/planes before discarding this new run's 3D files."""
    directory = Path(directory)
    metadata = read_json(directory / "simulation.json")
    files = sorted((directory / "fields").glob(f"{prefix}_bin_lev_{level}_ID_*_Part_*_t_{step}.vtk.bin.vtu"))
    if not files:
        raise FileNotFoundError(f"No finest-level field pieces at step {step} in {directory}")
    if step >= metadata["flowFieldStart"] or step == 0:
        cache = directory / "cache"
        cache.mkdir(exist_ok=True)
        settings = {key: options[key] for key in ("q_criterion", "x_limits", "y_limits", "z_limits", "downstream_positions")}
        settings["level"] = level
        write_json(cache / "settings.json", settings)
        field = load_velocity_field(files)
        diameter = 2 * geometry["radius"]
        center = np.asarray(geometry["center"])
        blocks = pv.MultiBlock()
        blocks["qcriterion"] = qcriterion_surface(field, geometry, options, spacing=spacing)
        blocks["z_midplane"] = velocity_slice(field, center, diameter, 2)
        for index, offset in enumerate(options["downstream_positions"]):
            blocks[f"x_{index}"] = velocity_slice(field, center, diameter, 0, offset)
        blocks.save(cache / f"snapshot_{step:012d}.vtm")
        # Read back every block before releasing the only complete volume copy.
        verified = pv.read(cache / f"snapshot_{step:012d}.vtm")
        if set(verified.keys()) != set(blocks.keys()):
            raise ValueError(f"Incomplete compact snapshot at step {step}")
        for key in blocks.keys():
            expected = blocks[key].n_points if blocks[key] is not None else 0
            actual = verified[key].n_points if verified[key] is not None else 0
            if actual != expected:
                raise ValueError(f"Incomplete {key} cache at step {step}; retaining original fields")
        del field, blocks, verified
    if not retain_fields:
        for path in files:
            path.unlink()
        for path in (directory / "fields").glob(f"{prefix}_bin_ID_*_t_{step}.vtk.pvtu"):
            path.unlink()

def plot_gif_frame(frame_runs, options, output_path, index, relative_time, quantities, *,
                   show_row_labels=True, show_time=True):
    """Render model rows with optional labels/time; release each volume before the next."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    output_path = Path(output_path)
    images, velocity_paths = [], []
    for run in frame_runs:
        geometry = run["geometry"]
        spacing = run["spacing"]
        variant = run.get("label", "rotor")
        cached = Path(run["paths"][0]).suffix == ".vtm"
        blocks = pv.read(run["paths"][0]) if cached else None
        field = None if cached else load_velocity_field(run["paths"])
        if "velocity" in quantities:
            path = output_path / f"velocity_{variant}_tsr_{run['tip_speed_ratio']:g}_{index:06d}.png"
            planes = [blocks[key] for key in ("z_midplane", "x_0", "x_1", "x_2")] if cached else None
            velocity_paths.append(plot_velocity_frame(field, geometry, options, path, run["time"], planes))
        if "qcriterion" in quantities:
            surface = blocks["qcriterion"] if cached else qcriterion_surface(field, geometry, options, spacing=spacing)
            images.append(render_surface(surface if surface is not None else pv.PolyData(), geometry, options))
        del field, blocks
    q_path = None
    if images:
        ncols = len({run["tip_speed_ratio"] for run in frame_runs})
        nrows = len(images) // ncols
        row_labels = ([frame_runs[row * ncols].get("label", "rotor").replace("_", " ").capitalize()
                       for row in range(nrows)] if show_row_labels else [])
        fig, axes, colorbar = image_gif_figure(nrows, ncols, options["image_size"], row_labels=row_labels, width=options.get("width"))
        try:
            for ax, image, run in zip(axes.flat, images, frame_runs):
                geometry = run["geometry"]
                spacing = run["spacing"]
                ax.imshow(image)
                caption = dict(transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.5))
                ax.text(0.03, 0.96, f"$\\lambda$ = {run['tip_speed_ratio']:g}", va="top", **caption)
                if show_time:
                    ax.text(0.03, 0.04, f"t = {run['time']:.3f} s", va="bottom", **caption)
                ax.set(xticks=[], yticks=[])
            fig.colorbar(ScalarMappable(norm=Normalize(*options["velocity_range"]), cmap=velocity_colormap),
                         cax=colorbar, ticks=np.linspace(*options["velocity_range"], plot_settings.gif_colorbar_ticks),
                         label=r"$|u|$ [m/s]")
            q_path = output_path / f"qcriterion_{index:06d}.png"
            save_gif_frame(fig, q_path, options)
        finally:
            plt.close(fig)
    return q_path, velocity_paths

def _initialize_snapshot_worker(style=None, rc_params=None):
    """Give each spawned process its own VTK context and one CPU thread."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vtkmodules.vtkCommonCore import vtkSMPTools, vtkMultiThreader
    from reference_repos.eddyson.src.eddyson.plot import settings as plot_settings
    vtkSMPTools.Initialize(1)
    vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    plt.style.use(plot_settings.style if style is None else style)
    plt.rcParams.update({**plot_settings.rc_params, **(rc_params or {}), "text.usetex": False})

def render_snapshot_sequence(jobs, max_workers=None, plot_function=plot_gif_frame, *, style=None, rc_params=None):
    """Render frames on all available CPUs unless a worker limit is supplied."""
    if max_workers is None:
        max_workers = available_cpu_workers()
    if max_workers < 1:
        raise ValueError("workers must be positive")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_initialize_snapshot_worker, initargs=(style, rc_params)) as pool:
        # Submit a bounded number of frames rather than queueing every volume.
        pending = []
        results = []
        for job in jobs:
            pending.append(pool.submit(plot_function, **job))
            if len(pending) >= max_workers:
                results.append(pending.pop(0).result())
                print(f"Rendered {len(results)}/{len(jobs)} frames", flush=True)
        results.extend(future.result() for future in pending)
    return results
