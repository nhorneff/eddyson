"""Reusable native-resolution VirtualFluids Q surfaces and off-screen rendering."""
from pathlib import Path

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
from vtkmodules.util.numpy_support import vtk_to_numpy
from reference_repos.eddyson.src.eddyson.plot.qcriterion import volume as qcriterion
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read
from reference_repos.eddyson.src.eddyson.io.virtualfluids import snapshot_files, snapshot_hub


def load_qcriterion_surface(field_files, iso_value):
    """Merge a snapshot before derivatives; retain native resolution and velocity colour."""
    if not np.isfinite(iso_value) or iso_value <= 0:
        raise ValueError('iso_value must be finite and positive')
    field_files = list(field_files)
    if not field_files:
        raise ValueError('A snapshot requires at least one field file')
    settings = qcriterion.q_criterion_plot_settings(
        iso_value=iso_value, decimate_reduction=None, show_turbine=False)
    processor = qcriterion.q_criterion_plotter(Path(field_files[0]).parent, Path(field_files[0]).parent,
                                            settings=settings)
    field = pv.merge([processor.add_velocity_vector(processor.load_field(path))
                      for path in field_files], merge_points=True)
    print(f'Computing VirtualFluids Q on {field.n_points:,} points.', flush=True)
    q_field = processor.compute_qcriterion(field)
    # Empty contours are valid during startup and still produce an animation frame.
    return q_field.contour(isosurfaces=[float(iso_value)], scalars=settings.qcriterion_name,
                           progress_bar=settings.progress_bar)


def render_surface(surface, *, image_size, camera_target, camera_offset, half_height,
                   velocity_cmap, color_steps, velocity_range):
    """Render with an explicit camera/scale so frames have identical framing."""
    plotter = pv.Plotter(off_screen=True, window_size=image_size)
    try:
        plotter.set_background('white')
        if surface.n_points:
            plotter.add_mesh(surface, scalars='velocity_magnitude', cmap=velocity_cmap,
                         n_colors=color_steps, clim=velocity_range, smooth_shading=True,
                         show_scalar_bar=False)
        plotter.camera_position = [camera_target + camera_offset, camera_target, (0, 0, 1)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = half_height
        plotter.reset_camera_clipping_range()
        plotter.render_window.Render()
        capture = vtkWindowToImageFilter()
        capture.SetInput(plotter.render_window)
        capture.ReadFrontBufferOff()
        capture.Update()
        rgb = vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(
            image_size[1], image_size[0], 3)[::-1].copy()
    finally:
        plotter.close()
    return rgb


def plot_qcriterion_snapshot(field_files, output_file, *, hub, iso_value, rotor_diameter,
                            xlim_d, zlim_d, velocity_range, color_steps, image_size):
    """Save one hub-relative side view; return its PNG path for GIF assembly."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from matplotlib.cm import ScalarMappable
    from reference_repos.eddyson.src.eddyson.plot.figures import velocity_colormap

    surface = load_qcriterion_surface(field_files, iso_value).translate(-np.asarray(hub), inplace=False)
    xmin, xmax = np.asarray(xlim_d) * rotor_diameter
    zmin, zmax = np.asarray(zlim_d) * rotor_diameter
    cmap = velocity_colormap.resampled(color_steps)
    rgb = render_surface(surface, image_size=image_size,
                         camera_target=np.array([(xmin+xmax)/2, 0., (zmin+zmax)/2]),
                         camera_offset=np.array([0., -1000., 0.]), half_height=(zmax-zmin)/2,
                         velocity_cmap=cmap, color_steps=color_steps, velocity_range=velocity_range)
    fig, ax = plt.subplots()
    try:
        ax.imshow(rgb, extent=(xmin/rotor_diameter, xmax/rotor_diameter,
                               zmin/rotor_diameter, zmax/rotor_diameter))
        ax.set(xlabel='x/D from hub', ylabel='z/D from hub')
        timestep = read.parse_binary_file_name(Path(field_files[0]).name)['t']
        ax.set_title(f'VF step {timestep}, Q = {iso_value:g} s$^{{-2}}$')
        edges = np.linspace(*velocity_range, color_steps + 1)
        fig.colorbar(ScalarMappable(norm=BoundaryNorm(edges, color_steps), cmap=cmap),
                     ax=ax, label=r'$|u|$ [m/s]')
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, bbox_inches=None)
    finally:
        plt.close(fig)
    return output_file


def _initialize_snapshot_worker(style, rc_params):
    """Give each spawned process its own plotting state and VTK thread budget."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from vtkmodules.vtkCommonCore import vtkSMPTools, vtkMultiThreader
    vtkSMPTools.Initialize(1)
    vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    plt.style.use(style)
    plt.rcParams.update(rc_params)


def render_snapshot_sequence(jobs, *, style, rc_params, max_workers=None,
                             plot_function=plot_qcriterion_snapshot):
    """Render independent snapshot jobs in processes; return paths in input order."""
    import os
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if not jobs:
        return []
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    if max_workers is not None and max_workers < 1:
        raise ValueError('max_workers must be positive or None')
    workers = min(len(jobs), available if max_workers is None else max_workers)
    print(f'Rendering {len(jobs)} snapshots with {workers} CPU workers.', flush=True)
    paths = [None] * len(jobs)
    # Spawn avoids sharing an initialized VTK/OpenGL context with child processes.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_initialize_snapshot_worker,
                             initargs=(style, rc_params)) as pool:
        futures = {pool.submit(plot_function, **job): index
                   for index, job in enumerate(jobs)}
        for completed, future in enumerate(as_completed(futures), start=1):
            paths[futures[future]] = future.result()
            print(f'Rendered {completed}/{len(jobs)}: {paths[futures[future]].name}', flush=True)
    return paths
