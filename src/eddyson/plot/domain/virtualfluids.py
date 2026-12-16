"""VirtualFluids exported domain and refinement bounds."""
import re
import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.plot.domain.plot import plot_domain, box_curves


def cell_bounds(mesh):
    """Bound only points referenced by cells, retaining genuine origin vertices."""
    if mesh.n_cells == 0:
        return None
    used = np.unique(mesh.cell_connectivity)
    points = mesh.points[used]
    return np.column_stack((points.min(axis=0), points.max(axis=0)))


def read_level_bounds(directory, prefix):
    pattern = re.compile(
        rf"{re.escape(prefix)}_bin_lev_(\d+)_ID_\d+_Part_\d+_t_0\.vtk\.bin\.vtu$"
    )
    level_bounds = {}
    for path in sorted(directory.glob(f"{prefix}_bin_lev_*_t_0.vtk.bin.vtu")):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        level = int(match.group(1))
        reader = pv.get_reader(path)
        reader.disable_all_point_arrays()
        reader.disable_all_cell_arrays()
        mesh = reader.read()
        box = cell_bounds(mesh)
        if box is None:
            del mesh
            continue
        if not np.isfinite(box).all():
            raise ValueError(f"Non-finite grid bounds in {path}")
        if level in level_bounds:
            box = np.column_stack((np.minimum(level_bounds[level][:, 0], box[:, 0]),
                                   np.maximum(level_bounds[level][:, 1], box[:, 1])))
        level_bounds[level] = box
        del mesh
    if 0 not in level_bounds:
        raise FileNotFoundError(f"No level-0 initialization grid for {prefix!r} in {directory}")
    return dict(sorted(level_bounds.items()))


def load_data(directory, prefix='hawc2'):
    return read_level_bounds(directory, prefix)


def postprocess_data(level_bounds, hub, settings):
    boxes = [(box - np.asarray(hub)[:, None]) / settings.geometry_diameter
             for box in level_bounds.values()]
    return dict(outer=box_curves(boxes[0]),
                inner=[box_curves(box) for box in boxes[1:]], bounds=boxes[0])


def plot_data(ax, data, settings):
    plot_domain(ax, data, settings)
