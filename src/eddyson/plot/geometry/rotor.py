"""Closed, extruded symmetric-airfoil STL rotors and fixed-camera animation."""

from pathlib import Path

import numpy as np
import pyvista as pv

from reference_repos.eddyson.src.eddyson.plot.animation.layout import image_gif_figure, save_gif_frame


def extruded_airfoil(chord, height, thickness=0.18, mounting_fraction=0.25, points=81):
    """Build a watertight NACA 00xx blade in metres, centered on its mount.

    Cosine LE/TE sampling follows the runner's windIO geometry helper. The
    closed trailing-edge NACA polynomial supplies a visual section where
    the exercise input provides only aerodynamic polars, not coordinates.
    """
    if (chord <= 0 or height <= 0 or not 0 < thickness < 1
            or not 0 <= mounting_fraction <= 1 or points < 10):
        raise ValueError("Use positive blade dimensions, a valid thickness/mount fraction and >=10 profile points")
    x = (1 - np.cos(np.linspace(0, np.pi, points))) / 2
    y = 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    y[-1] = 0  # Close the trailing edge exactly.
    profile = np.column_stack([np.r_[x, x[-2:0:-1]] - mounting_fraction,
                               np.r_[y, -y[-2:0:-1]], np.zeros(2 * points - 2)])
    profile[:, :2] *= chord
    profile[:, 2] = -height / 2
    polygon = pv.PolyData(profile, faces=np.r_[len(profile), np.arange(len(profile))])
    return polygon.extrude((0, 0, height), capping=True).triangulate().clean().compute_normals(
        consistent_normals=True, auto_orient_normals=True, split_vertices=False)


def export_rotor_stl(geometry, options, directory):
    """Export the full rotor at azimuth zero and its reusable extruded blade."""
    turbine = geometry
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    blade = extruded_airfoil(turbine["chord"], turbine["height"], options["airfoil_thickness"],
                             options["airfoil_mounting_fraction"], options["airfoil_points"])
    blade.save(directory / "blade.stl")
    # Native theta starts at +y and increases towards -x. Chord points opposite
    # blade motion; positive pitch reduces the native angle of attack.
    blade = blade.rotate_z(-turbine["pitch"], inplace=False).translate((0, turbine["radius"], 0), inplace=False)
    rotor = pv.merge([blade.rotate_z(360 * index / turbine["blades"], inplace=False)
                      for index in range(turbine["blades"])], merge_points=False)
    output = directory / "rotor.stl"
    rotor.save(output)
    return output


def render_rotor(mesh, options):
    """Render the STL at a fixed scale, with a stationary rotor-path reference."""
    plotter = pv.Plotter(off_screen=True, window_size=options["geometry_image_size"])
    try:
        plotter.set_background("white")
        plotter.add_mesh(mesh, color=options["geometry_color"], smooth_shading=True, show_scalar_bar=False)
        # The mesh is already normalized by D; these rings are reference paths.
        angles = np.linspace(0, 2 * np.pi, 101)
        for z in [mesh.bounds[4], mesh.bounds[5]]:
            ring = np.column_stack([0.5 * np.cos(angles), 0.5 * np.sin(angles), np.full_like(angles, z)])
            plotter.add_lines(ring, connected=True, color="lightgray", width=1)
        plotter.camera_position = [options["geometry_camera_offset"], (0, 0, 0), (0, 0, 1)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = options["geometry_camera_half_height"]
        plotter.reset_camera_clipping_range()
        return plotter.screenshot(return_img=True)
    finally:
        plotter.close()


def plot_rotor_frame(frame_runs, options, output_path, index, relative_time, quantities, stl_file):
    """Three STL panels using native rotor angles interpolated to Q frame times."""
    import matplotlib.pyplot as plt

    rotor = pv.read(stl_file)
    fig, axes, _ = image_gif_figure(1, len(frame_runs), options["geometry_image_size"], colorbar=False, width=options.get("width"))
    try:
        for ax, run in zip(axes.flat, frame_runs):
            diameter = 2 * run["geometry"]["radius"]
            mesh = rotor.rotate_z(run["azimuth"], inplace=False)
            mesh.points /= diameter
            ax.imshow(render_rotor(mesh, options))
            ax.text(0.03, 0.96, f"$\\lambda$ = {run['tip_speed_ratio']:g}",
                    transform=ax.transAxes, va="top")
            ax.axis("off")
        output = Path(output_path) / f"geometry_{index:06d}.png"
        save_gif_frame(fig, output, options)
    finally:
        plt.close(fig)
    return output
