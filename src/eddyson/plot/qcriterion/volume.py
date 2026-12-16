"""Q-isosurface extraction, camera setup and turbine-overlay rendering."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from reference_repos.eddyson.src.eddyson.plot import settings as settings
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read
from reference_repos.eddyson.src.eddyson.io.virtualfluids import (
    default_field_pattern,
    default_alm_pattern,
    default_velocity_components,
    parse_timestep,
)
from reference_repos.eddyson.src.eddyson.flow.fields import compute_qcriterion_field
from reference_repos.eddyson.src.eddyson.plot.geometry.turbine import htc_turbine_geometry, load_htc_turbine_geometry, htc_turbine_meshes


try:
    from numpy._core.multiarray import asarray as _numpy_asarray
except ImportError:
    _numpy_asarray = np.asarray


@dataclass(frozen=True)
class q_criterion_plot_settings:
    # Sampling stride relative to the native level-0 cell spacing. A factor of 1
    # preserves the native resolution; 2 samples at every second cell spacing.
    downsampling_factor: int = 1

    # Plotting and processing bounds in the form ((xmin, xmax), (ymin, ymax), (zmin, zmax)).
    # Use None for any side that should keep the raw field bound.
    bounds: tuple[
        tuple[float | None, float | None],
        tuple[float | None, float | None],
        tuple[float | None, float | None],
    ] | None = None

    # Q value used for the isosurface. If None, iso_percentile selects it automatically.
    iso_value: float | None = None

    # Percentile of positive Q values used as the isosurface level when iso_value is None.
    iso_percentile: float = 98.0

    # Fraction of surface triangles removed after contouring. None disables decimation.
    decimate_reduction: float | None = 0.5

    # Overlay turbine geometry on top of the q-criterion surface.
    show_turbine: bool = True

    # Output image size in pixels as (width, height).
    image_size: tuple[int, int] = (1400, 950)

    # Colormap for the q-criterion isosurface. The scalar is velocity magnitude |u|.
    cmap: str = "viridis"

    # Opacity of the q-criterion isosurface. Values close to 1 avoid ambiguous
    # front/back ordering artefacts from transparent 3D surfaces.
    surface_opacity: float = 0.9

    # Plot background color.
    background: str = "white"

    # Point-data array name used for the computed q-criterion field.
    qcriterion_name: str = "qcriterion"

    # Point-data array name used for the assembled vector velocity field.
    velocity_name: str = "velocity"

    # Point-data array name used to color the q-criterion isosurface by |u|.
    velocity_magnitude_name: str = "velocity_magnitude"

    # Show PyVista/VTK progress bars for expensive operations.
    progress_bar: bool = False

    # HTC file used to build turbine geometry. If None, ALM points are plotted as fallback.
    htc_file: Path | None = None

    # HAWC2 model folder used to resolve relative HTC data paths such as ./data/*.dat.
    model_path: Path | None = None

    # PyVista camera preset. Use strings like "xy", "xz", "yz", "iso"/"isometric",
    # or a full camera tuple: (position, focal_point, view_up). If camera_location
    # is set, this is used only to choose the default view-up direction; it does
    # not override the explicit camera location.
    camera_position: str | tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] = "isometric"

    # Explicit camera xyz location in simulation coordinates. If set, the camera
    # is placed here and looks at camera_focal_point or at the center of bounds.
    # With perspective projection this behaves like a physical camera position.
    # With parallel projection it mainly sets the viewing direction.
    camera_location: tuple[float, float, float] | None = None

    # Explicit point looked at by camera_location. If None, uses the center of bounds.
    camera_focal_point: tuple[float, float, float] | None = None

    # Camera up direction. If None, a sensible direction is selected from camera_position.
    # The plotter projects this onto the image plane so it does not become
    # nearly parallel to the viewing direction when looking up from a low camera.
    camera_view_up: tuple[float, float, float] | None = None

    # Camera zoom factor applied after camera_position. Values > 1 zoom in.
    zoom: float = 1.15

    # Render with parallel projection instead of perspective projection. This
    # removes vanishing-point convergence for a true orthographic/isometric
    # engineering-style view, but camera_location no longer acts like a human
    # eye point with distance and height perspective.
    parallel_projection: bool = False


class q_criterion_plotter:
    def __init__(
        self,
        raw_dir: Path,
        output_dir: Path,
        *,
        field_pattern: str = default_field_pattern,
        alm_pattern: str = default_alm_pattern,
        velocity_components: tuple[str, str, str] = default_velocity_components,
        settings: q_criterion_plot_settings | None = None,
        log: Callable[[str], None] | None = print,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)
        self.field_pattern = field_pattern
        self.alm_pattern = alm_pattern
        self.velocity_components = tuple(velocity_components)
        self.settings = settings or q_criterion_plot_settings()
        self.log = log
        self._htc_geometry: htc_turbine_geometry | None = None

    def _log(self, message: str) -> None:
        if self.log is not None:
            self.log(str(message))

    def field_files(self) -> list[Path]:
        return read.field_files(self.raw_dir, self.field_pattern)

    def latest_field_file(self) -> Path:
        files = self.field_files()
        if not files:
            raise FileNotFoundError(f"No 3D field files found in {self.raw_dir} matching '{self.field_pattern}'.")
        return files[-1]

    def alm_files(self) -> list[Path]:
        return read.alm_files(self.raw_dir, self.alm_pattern)

    def matching_alm_file(self, timestep: int) -> Path | None:
        return read.matching_alm_file(self.raw_dir, timestep, self.alm_pattern)

    def load_field(self, field_file: Path) -> pv.UnstructuredGrid:
        return read.load_field(field_file)

    def add_velocity_vector(self, field: pv.DataSet) -> pv.DataSet:
        return read.add_velocity_vector(field, self.velocity_components, velocity_name=self.settings.velocity_name)

    def resolve_bounds(self, field: pv.DataSet) -> tuple[float, float, float, float, float, float]:
        field_bounds = tuple(float(value) for value in field.bounds)
        if self.settings.bounds is None:
            return field_bounds

        resolved = []
        for axis_index, limits in enumerate(self.settings.bounds):
            field_min = field_bounds[2 * axis_index]
            field_max = field_bounds[2 * axis_index + 1]
            lower, upper = limits
            resolved.extend(
                [
                    field_min if lower is None else float(lower),
                    field_max if upper is None else float(upper),
                ]
            )
        return tuple(resolved)

    def make_sampling_grid(self, field: pv.DataSet, bounds: Iterable[float]) -> pv.ImageData:
        factor = self.settings.downsampling_factor
        if isinstance(factor, bool) or int(factor) != factor or int(factor) < 1:
            raise ValueError(f"downsampling_factor must be a positive integer, got {factor!r}.")
        factor = int(factor)

        if field.n_cells == 0:
            raise ValueError("Cannot determine native spacing from a field without cells.")
        cell_bounds = tuple(float(value) for value in field.get_cell(0).bounds)
        native_spacing = tuple(cell_bounds[2 * axis + 1] - cell_bounds[2 * axis] for axis in range(3))
        if any(not np.isfinite(value) or value <= 0.0 for value in native_spacing):
            raise ValueError(f"Cannot determine positive native cell spacing from {cell_bounds}.")

        bounds = tuple(float(value) for value in bounds)
        spacing = tuple(factor * value for value in native_spacing)
        dimensions = tuple(
            max(int(np.floor((bounds[2 * axis + 1] - bounds[2 * axis]) / spacing[axis])) + 1, 2)
            for axis in range(3)
        )
        return pv.ImageData(dimensions=dimensions, spacing=spacing, origin=(bounds[0], bounds[2], bounds[4]))

    def crop_field_to_bounds(self, field: pv.DataSet, bounds: Iterable[float]) -> pv.DataSet:
        bounds = tuple(float(value) for value in bounds)
        points = np.asarray(field.points)
        mask = (
            (points[:, 0] >= bounds[0])
            & (points[:, 0] <= bounds[1])
            & (points[:, 1] >= bounds[2])
            & (points[:, 1] <= bounds[3])
            & (points[:, 2] >= bounds[4])
            & (points[:, 2] <= bounds[5])
        )
        if not np.any(mask):
            raise ValueError(f"No field points found inside q-criterion bounds {bounds}.")
        if np.all(mask):
            return field
        self._log(f"QCriterion: cropping source field to {int(np.count_nonzero(mask)):,} points in plotting bounds.")
        return field.extract_points(
            mask,
            adjacent_cells=True,
            include_cells=True,
            progress_bar=self.settings.progress_bar,
        )

    def downsample_field(self, field: pv.DataSet) -> pv.ImageData:
        field = self.add_velocity_vector(field)
        bounds = self.resolve_bounds(field)
        field = self.crop_field_to_bounds(field, bounds)
        grid = self.make_sampling_grid(field, bounds)
        self._log(
            "QCriterion: sampling grid dimensions "
            f"{tuple(int(value) for value in grid.dimensions)}, spacing "
            f"{tuple(float(value) for value in grid.spacing)}."
        )
        sampled = grid.sample(
            field,
            pass_cell_data=False,
            pass_point_data=True,
            progress_bar=self.settings.progress_bar,
        )

        valid_mask_name = "vtkValidPointMask"
        if valid_mask_name in sampled.point_data:
            valid = read.get_point_array(sampled, valid_mask_name).astype(bool)
            velocity = np.asarray(sampled.point_data[self.settings.velocity_name])
            velocity[~valid] = np.nan
            sampled.point_data[self.settings.velocity_name] = velocity
        return sampled

    def compute_qcriterion(self, sampled_field: pv.ImageData) -> pv.ImageData:
        return compute_qcriterion_field(
            sampled_field, velocity_name=self.settings.velocity_name,
            qcriterion_name=self.settings.qcriterion_name,
            velocity_magnitude_name=self.settings.velocity_magnitude_name,
            progress_bar=self.settings.progress_bar)

    def choose_iso_value(self, q_field: pv.DataSet) -> float:
        if self.settings.iso_value is not None:
            return float(self.settings.iso_value)

        q_values = read.to_numpy_array(q_field.point_data[self.settings.qcriterion_name])
        positive = q_values[np.isfinite(q_values) & (q_values > 0.0)]
        if positive.size == 0:
            raise ValueError("Q-criterion field has no positive finite values for automatic isovalue selection.")
        return float(np.percentile(positive, float(self.settings.iso_percentile)))

    def extract_isosurface(self, q_field: pv.DataSet, iso_value: float) -> pv.PolyData:
        surface = q_field.contour(
            isosurfaces=[float(iso_value)],
            scalars=self.settings.qcriterion_name,
            progress_bar=self.settings.progress_bar,
        )
        if surface.n_points == 0 or surface.n_cells == 0:
            raise ValueError(f"No q-criterion isosurface found for iso_value={iso_value:g}.")

        if self.settings.decimate_reduction is not None and surface.n_cells > 0:
            reduction = float(self.settings.decimate_reduction)
            if reduction > 0.0:
                surface = surface.extract_surface(algorithm=None).triangulate().decimate_pro(
                    min(reduction, 0.99),
                    preserve_topology=True,
                    progress_bar=self.settings.progress_bar,
                )
        return surface

    def build_isosurface(self, field_file: Path) -> tuple[pv.PolyData, float, int]:
        timestep = parse_timestep(field_file)
        self._log(f"QCriterion: loading 3D field {Path(field_file).name}.")
        field = self.load_field(field_file)
        self._log(
            "QCriterion: sampling field with downsampling factor "
            f"{int(self.settings.downsampling_factor)} before q-criterion evaluation."
        )
        sampled = self.downsample_field(field)
        self._log("QCriterion: computing q-criterion on the sampled field.")
        q_field = self.compute_qcriterion(sampled)
        iso_value = self.choose_iso_value(q_field)
        self._log(f"QCriterion: extracting q={iso_value:.6g} isosurface.")
        surface = self.extract_isosurface(q_field, iso_value)
        return surface, iso_value, timestep

    def htc_geometry(self) -> htc_turbine_geometry | None:
        if self.settings.htc_file is None:
            return None
        if self._htc_geometry is None:
            self._htc_geometry = load_htc_turbine_geometry(self.settings.htc_file, self.settings.model_path)
        return self._htc_geometry

    def add_alm_point_turbine(self, plotter: pv.Plotter, alm_file: Path) -> None:
        alm = pv.read(alm_file)
        masks = {
            "Tower": ("#777777", 7.0),
            "Hub": ("#555555", 9.0),
            "Blade": ("#111111", 5.0),
        }
        for name, (color, point_size) in masks.items():
            if name not in alm.point_data:
                continue
            mask = read.get_point_array(alm, name).astype(bool)
            if not np.any(mask):
                continue
            points = pv.PolyData(read.to_numpy_array(alm.points[mask]))
            plotter.add_mesh(
                points,
                color=color,
                point_size=point_size,
                render_points_as_spheres=True,
                label=name,
            )

    def add_htc_turbine(self, plotter: pv.Plotter, alm_file: Path, geometry: htc_turbine_geometry) -> None:
        for mesh, color, label in self.htc_turbine_meshes(alm_file, geometry):
            plotter.add_mesh(mesh, color=color, smooth_shading=True, label=label)

    def htc_turbine_meshes(self, alm_file: Path, geometry: htc_turbine_geometry) -> list[tuple[pv.PolyData, str, str]]:
        return htc_turbine_meshes(alm_file, geometry)

    def save_screenshot(self, plotter: pv.Plotter, output_file: Path) -> None:
        active_asarray = np.asarray
        try:
            np.asarray = _numpy_asarray
            plotter.screenshot(str(output_file), return_img=False)
        finally:
            np.asarray = active_asarray

    def plot_bounds_for_surface(self, surface: pv.DataSet) -> tuple[float, float, float, float, float, float]:
        surface_bounds = tuple(float(value) for value in surface.bounds)
        if self.settings.bounds is None:
            return surface_bounds

        resolved = []
        for axis_index, limits in enumerate(self.settings.bounds):
            surface_min = surface_bounds[2 * axis_index]
            surface_max = surface_bounds[2 * axis_index + 1]
            lower, upper = limits
            resolved.extend(
                [
                    surface_min if lower is None else float(lower),
                    surface_max if upper is None else float(upper),
                ]
            )
        return tuple(resolved)

    def fixed_camera_position(
        self,
        camera_position: str,
        bounds: tuple[float, float, float, float, float, float],
    ):
        center = np.array(
            [
                0.5 * (bounds[0] + bounds[1]),
                0.5 * (bounds[2] + bounds[3]),
                0.5 * (bounds[4] + bounds[5]),
            ],
            dtype=float,
        )
        extent = np.array([bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]], dtype=float)
        distance = max(float(np.linalg.norm(extent)) * 1.75, 1.0)
        camera_key = camera_position.lower()

        if camera_key == "xy":
            direction = np.array([0.0, 0.0, 1.0])
            view_up = (0.0, 1.0, 0.0)
        elif camera_key == "yx":
            direction = np.array([0.0, 0.0, -1.0])
            view_up = (0.0, 1.0, 0.0)
        elif camera_key == "xz":
            direction = np.array([0.0, -1.0, 0.0])
            view_up = (0.0, 0.0, 1.0)
        elif camera_key == "zx":
            direction = np.array([0.0, 1.0, 0.0])
            view_up = (0.0, 0.0, 1.0)
        elif camera_key == "yz":
            direction = np.array([1.0, 0.0, 0.0])
            view_up = (0.0, 0.0, 1.0)
        elif camera_key == "zy":
            direction = np.array([-1.0, 0.0, 0.0])
            view_up = (0.0, 0.0, 1.0)
        else:
            direction = np.array([1.0, -1.0, 0.75])
            direction = direction / np.linalg.norm(direction)
            view_up = (0.0, 0.0, 1.0)

        position = center + distance * direction
        view_up = self.stable_view_up(position, center, view_up)
        return tuple(position), tuple(center), view_up

    def bounds_center(self, bounds: tuple[float, float, float, float, float, float]) -> tuple[float, float, float]:
        return (
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[4] + bounds[5]),
        )

    def stable_view_up(
        self,
        camera_location: Iterable[float],
        camera_focal_point: Iterable[float],
        preferred_view_up: Iterable[float],
    ) -> tuple[float, float, float]:
        camera_location = np.array(tuple(float(value) for value in camera_location), dtype=float)
        camera_focal_point = np.array(tuple(float(value) for value in camera_focal_point), dtype=float)
        preferred = np.array(tuple(float(value) for value in preferred_view_up), dtype=float)

        direction = camera_focal_point - camera_location
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 1.0e-12:
            return tuple(preferred)
        direction /= direction_norm

        preferred_norm = float(np.linalg.norm(preferred))
        if preferred_norm <= 1.0e-12:
            preferred = np.array([0.0, 0.0, 1.0])
        else:
            preferred /= preferred_norm

        view_up = preferred - float(np.dot(preferred, direction)) * direction
        if float(np.linalg.norm(view_up)) <= 1.0e-8:
            for candidate in (
                np.array([0.0, 0.0, 1.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
            ):
                view_up = candidate - float(np.dot(candidate, direction)) * direction
                if float(np.linalg.norm(view_up)) > 1.0e-8:
                    break

        view_up /= max(float(np.linalg.norm(view_up)), 1.0e-12)
        return tuple(float(value) for value in view_up)

    def apply_camera(self, plotter: pv.Plotter, bounds: tuple[float, float, float, float, float, float]) -> None:
        plotter.reset_camera(bounds=bounds)
        camera_position = self.settings.camera_position
        if self.settings.camera_location is not None:
            if isinstance(camera_position, str):
                _, _, default_view_up = self.fixed_camera_position(camera_position, bounds)
            else:
                default_view_up = camera_position[2]
            camera_location = tuple(float(value) for value in self.settings.camera_location)
            camera_focal_point = tuple(float(value) for value in (self.settings.camera_focal_point or self.bounds_center(bounds)))
            camera_view_up = self.stable_view_up(
                camera_location,
                camera_focal_point,
                self.settings.camera_view_up or default_view_up,
            )
            plotter.camera_position = (
                camera_location,
                camera_focal_point,
                camera_view_up,
            )
        elif isinstance(camera_position, str):
            camera_key = camera_position.lower()
            if camera_key in {"xy", "yx", "xz", "zx", "yz", "zy", "iso", "isometric"}:
                plotter.camera_position = self.fixed_camera_position(camera_key, bounds)
            else:
                plotter.camera_position = camera_position
        else:
            plotter.camera_position = camera_position
        if self.settings.parallel_projection:
            plotter.enable_parallel_projection()
        else:
            plotter.disable_parallel_projection()
        plotter.camera.zoom(float(self.settings.zoom))

    def triangulated_faces(self, mesh: pv.PolyData) -> tuple[pv.PolyData, np.ndarray, np.ndarray]:
        mesh = mesh.extract_surface(algorithm=None).triangulate()
        points = read.to_numpy_array(mesh.points)
        faces_flat = read.to_numpy_array(mesh.faces).astype(int)
        faces = []
        offset = 0
        while offset < len(faces_flat):
            n_face_points = int(faces_flat[offset])
            ids = faces_flat[offset + 1:offset + 1 + n_face_points]
            if n_face_points == 3:
                faces.append(ids)
            elif n_face_points > 3:
                for i in range(1, n_face_points - 1):
                    faces.append([ids[0], ids[i], ids[i + 1]])
            offset += n_face_points + 1
        if not faces:
            raise ValueError("Cannot render an empty q-criterion surface.")
        return mesh, points, np.asarray(faces, dtype=int)

    def matplotlib_view_angles(
        self,
        bounds: tuple[float, float, float, float, float, float],
    ) -> tuple[float, float]:
        if self.settings.camera_location is not None:
            focal_point = np.array(self.settings.camera_focal_point or self.bounds_center(bounds), dtype=float)
            camera_location = np.array(self.settings.camera_location, dtype=float)
            view_vector = camera_location - focal_point
            distance = float(np.linalg.norm(view_vector))
            if distance > 1.0e-12:
                view_vector /= distance
                elev = np.degrees(np.arcsin(np.clip(view_vector[2], -1.0, 1.0)))
                azim = np.degrees(np.arctan2(view_vector[1], view_vector[0]))
                return float(elev), float(azim)

        camera_position = self.settings.camera_position
        if isinstance(camera_position, tuple):
            view_vector = np.array(camera_position[0], dtype=float) - np.array(camera_position[1], dtype=float)
            distance = float(np.linalg.norm(view_vector))
            if distance > 1.0e-12:
                view_vector /= distance
                return (
                    float(np.degrees(np.arcsin(np.clip(view_vector[2], -1.0, 1.0)))),
                    float(np.degrees(np.arctan2(view_vector[1], view_vector[0]))),
                )

        camera_key = str(camera_position).lower()
        if camera_key == "xy":
            return 90.0, 0.0
        if camera_key == "yx":
            return -90.0, 0.0
        if camera_key == "xz":
            return 0.0, -90.0
        if camera_key == "zx":
            return 0.0, 90.0
        if camera_key == "yz":
            return 0.0, 0.0
        if camera_key == "zy":
            return 0.0, 180.0
        return 25.0, 210.0

    def add_polydata_collection(
        self,
        ax,
        mesh: pv.PolyData,
        *,
        color: str,
        alpha: float,
        zorder: int,
    ) -> None:
        _, points, faces = self.triangulated_faces(mesh)
        collection = Poly3DCollection(
            points[faces],
            facecolors=color,
            edgecolors="none",
            linewidths=0.0,
            alpha=float(alpha),
            zorder=int(zorder),
            zsort="average",
        )
        ax.add_collection3d(collection)

    def add_matplotlib_alm_points(self, ax, alm_file: Path) -> None:
        alm = pv.read(alm_file)
        masks = {
            "Tower": ("#777777", 6.0),
            "Hub": ("#555555", 10.0),
            "Blade": ("#111111", 5.0),
        }
        for name, (color, point_size) in masks.items():
            if name not in alm.point_data:
                continue
            mask = read.get_point_array(alm, name).astype(bool)
            if not np.any(mask):
                continue
            points = read.to_numpy_array(alm.points[mask])
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], color=color, s=point_size, depthshade=False)

    def save_plot(
        self,
        surface: pv.PolyData,
        *,
        timestep: int,
        iso_value: float,
        output_file: Path | None = None,
    ) -> Path:
        output_file = Path(output_file) if output_file is not None else self.output_dir / f"qcriterion_iso_t{timestep}.png"
        output_file.parent.mkdir(parents=True, exist_ok=True)

        font_size = int(settings.font_size)
        plot_bounds = self.plot_bounds_for_surface(surface)
        surface, points, faces = self.triangulated_faces(surface)

        velocity_magnitude = read.to_numpy_array(surface.point_data[self.settings.velocity_magnitude_name])
        face_velocity = np.nanmean(velocity_magnitude[faces], axis=1)
        finite_velocity = face_velocity[np.isfinite(face_velocity)]
        if finite_velocity.size == 0:
            raise ValueError("Q-criterion surface has no finite velocity magnitude values for coloring.")

        vmin = float(np.nanmin(finite_velocity))
        vmax = float(np.nanmax(finite_velocity))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1.0e-12

        cmap = mpl.colormaps[self.settings.cmap]
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        face_colors = cmap(norm(np.nan_to_num(face_velocity, nan=vmin)))
        face_colors[:, 3] = np.clip(float(self.settings.surface_opacity), 0.0, 1.0)

        dpi = 200
        fig = plt.figure(
            figsize=(self.settings.image_size[0] / dpi, self.settings.image_size[1] / dpi),
            dpi=dpi,
            facecolor=self.settings.background,
        )
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(self.settings.background)
        ax.computed_zorder = False
        try:
            ax.set_proj_type("ortho" if self.settings.parallel_projection else "persp")
        except AttributeError:
            pass

        mesh3d = Poly3DCollection(
            points[faces],
            facecolors=face_colors,
            edgecolors="none",
            linewidths=0.0,
            antialiased=False,
            zorder=1,
            zsort="average",
        )
        ax.add_collection3d(mesh3d)

        if self.settings.show_turbine:
            alm_file = self.matching_alm_file(timestep)
            if alm_file is not None:
                geometry = self.htc_geometry()
                if geometry is not None:
                    self._log(
                        "QCriterion: overlaying turbine geometry from "
                        f"{Path(self.settings.htc_file).name}, placed with {alm_file.name}."
                    )
                    for mesh, color, _label in self.htc_turbine_meshes(alm_file, geometry):
                        self.add_polydata_collection(ax, mesh, color=color, alpha=0.95, zorder=3)
                else:
                    self._log(f"QCriterion: overlaying turbine ALM points from {alm_file.name}.")
                    self.add_matplotlib_alm_points(ax, alm_file)
            else:
                self._log("QCriterion: no ALM turbine file found for overlay.")

        ax.set_xlim(plot_bounds[0], plot_bounds[1])
        ax.set_ylim(plot_bounds[2], plot_bounds[3])
        ax.set_zlim(plot_bounds[4], plot_bounds[5])
        ax.set_box_aspect(
            [
                max(plot_bounds[1] - plot_bounds[0], 1.0e-12),
                max(plot_bounds[3] - plot_bounds[2], 1.0e-12),
                max(plot_bounds[5] - plot_bounds[4], 1.0e-12),
            ]
        )

        elev, azim = self.matplotlib_view_angles(plot_bounds)
        try:
            ax.view_init(elev=elev, azim=azim, roll=0.0)
        except TypeError:
            ax.view_init(elev=elev, azim=azim)

        ax.set_xlabel("x [m]", fontsize=font_size)
        ax.set_ylabel("y [m]", fontsize=font_size)
        ax.set_zlabel("z [m]", fontsize=font_size)
        ax.tick_params(labelsize=font_size)
        ax.set_title(f"Q-criterion isosurface, t={timestep}, Q={iso_value:.4g}", fontsize=font_size, y=0.98)

        scalar_mappable = cm.ScalarMappable(cmap=cmap, norm=norm)
        scalar_mappable.set_array([])
        colorbar = fig.colorbar(
            scalar_mappable,
            ax=ax,
            orientation="horizontal",
            fraction=0.045,
            pad=0.08,
            aspect=45,
        )
        colorbar.set_label("|u| [m/s]", fontsize=font_size)
        colorbar.ax.tick_params(labelsize=font_size)
        n_ticks = max(int(settings.colorbar_n_ticks), 2)
        colorbar.set_ticks(np.linspace(vmin, vmax, n_ticks))

        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.11)
        fig.savefig(output_file, dpi=dpi, facecolor=self.settings.background)
        plt.close(fig)
        self._log(f"QCriterion: saved {output_file}.")
        return output_file

    def plot_file(self, field_file: Path, *, output_file: Path | None = None) -> Path:
        surface, iso_value, timestep = self.build_isosurface(Path(field_file))
        return self.save_plot(surface, timestep=timestep, iso_value=iso_value, output_file=output_file)

    def plot_latest(self, *, output_file: Path | None = None) -> Path:
        return self.plot_file(self.latest_field_file(), output_file=output_file)


def plot_latest_qcriterion(
    raw_dir: Path,
    output_dir: Path,
    *,
    settings: q_criterion_plot_settings | None = None,
    field_pattern: str = default_field_pattern,
    alm_pattern: str = default_alm_pattern,
    output_file: Path | None = None,
    log: Callable[[str], None] | None = print,
) -> Path:
    plotter = q_criterion_plotter(
        raw_dir,
        output_dir,
        field_pattern=field_pattern,
        alm_pattern=alm_pattern,
        settings=settings,
        log=log,
    )
    return plotter.plot_latest(output_file=output_file)
