"""Blade-resolved PLOT3D geometry in the common x-directed flow frame."""

from pathlib import Path
import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.io.ellipsys import records
from reference_repos.eddyson.src.eddyson.plot.mesh.plot import section_segments, plot_section


def load_data(directory):
    """Load coordinates only, plus named boundary patches (Fortran indices)."""
    directory = Path(directory)
    blocks = []
    with (directory / 'grid.xyz').open('rb') as stream:
        records = records(stream)
        count = records.integer()
        dimensions = np.frombuffer(records.read(), '<i4').reshape(count, 3)
        for shape in dimensions:
            points = np.frombuffer(records.read(), '<f4').reshape(3, -1).T.copy()
            if len(points) != np.prod(shape) or not np.isfinite(points).all():
                raise ValueError('Invalid PLOT3D coordinate block')
            mesh = pv.StructuredGrid()
            mesh.points = points
            mesh.dimensions = shape
            blocks.append(mesh)
        if stream.read(1):
            raise ValueError('Unexpected trailing PLOT3D coordinate records')
    text = (directory / 'grid.xyz.fvbnd').read_text().split('BOUNDARIES', 1)
    names = text[0].splitlines()[1:]
    names = [name.strip() for name in names if name.strip()]
    patches = []
    for line in text[1].splitlines():
        row = line.split()
        if not row:
            continue
        kind, block, *limits = map(int, row[:8])
        patches.append((names[kind - 1], block - 1,
                        tuple(slice(limits[i] - 1, limits[i + 1]) for i in (0, 2, 4))))
    return dict(blocks=blocks, patches=patches)


def boundary_curves(data, kinds, hub):
    """Actual patch perimeters, not an enclosing cuboid."""
    curves = []
    for kind, block, slices in data['patches']:
        if kind not in kinds:
            continue
        mesh = data['blocks'][block]
        xyz = np.asarray(mesh.points).reshape((*mesh.dimensions, 3), order='F')
        face = xyz[slices].squeeze()
        if face.ndim != 3:
            raise ValueError('Expected a two-dimensional boundary patch')
        for curve in (face[0], face[-1], face[:, 0], face[:, -1]):
            curves.append((curve - hub)[:, [2, 0, 1]])
    if not curves:
        raise ValueError(f'No boundary patches for {kinds}')
    return curves


def structured_section_segments(mesh, x_plane, stride):
    """Intersect original cell faces; stride selects logical grid surfaces.

    Keep every vertex along selected surfaces so thinning never substitutes
    coarse hexahedra or draws chords across curved rows of cells.
    """
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError('Mesh stride must be a positive integer')
    if not mesh.bounds[0] <= x_plane <= mesh.bounds[1]:
        return np.empty((0, 2, 2))
    ids = np.arange(mesh.n_points).reshape(mesh.dimensions, order='F')
    faces = []
    for axis, n in enumerate(mesh.dimensions):
        selected = np.unique(np.r_[np.arange(0, n, stride), n - 1])
        planes = np.moveaxis(ids, axis, 0)[selected]
        corners = np.stack((planes[:, :-1, :-1], planes[:, 1:, :-1],
                            planes[:, 1:, 1:], planes[:, :-1, 1:]), axis=-1).reshape(-1, 4)
        faces.append(np.column_stack((np.full(len(corners), 4), corners)))
    return section_segments(pv.PolyData(mesh.points, np.concatenate(faces)), x_plane)


def postprocess_data(data, settings, root_axis=None):
    hub = np.asarray(settings.qcriterion_br_hub)
    segments = []
    for mesh in data['blocks']:
        # Rotate a copy; raw coordinates remain reusable by the domain plot.
        aligned = pv.StructuredGrid()
        aligned.dimensions = mesh.dimensions
        aligned.points = (np.asarray(mesh.points) - hub)[:, [2, 0, 1]]
        section = structured_section_segments(
            aligned, settings.mesh_plane_x_D * settings.geometry_diameter, settings.mesh_stride)
        if len(section):
            segments.append(section / settings.geometry_diameter)
    walls = [curve[:, 1:] / settings.geometry_diameter
             for curve in boundary_curves(data, {'wall'}, hub)]
    # Keep only the three blade surfaces, with no hub or root connectors.
    blade = pv.read(settings.GEOMETRY_ROOT / 'stl' / settings.mesh_br_blade_stl)
    points = np.asarray(blade.points, dtype=float).copy()
    points[:, 1] *= -1  # QBlade -> axial/tangential/radial convention.
    pitch = np.deg2rad(settings.mesh_br_pitch_deg)
    x, y = points[:, 0].copy(), points[:, 1].copy()
    points[:, 0] = np.cos(pitch)*x - np.sin(pitch)*y
    points[:, 1] = np.sin(pitch)*x + np.cos(pitch)*y
    cone = np.deg2rad(settings.mesh_br_cone_deg)
    span = points[:, 2] - points[:, 2].min()
    points[:, 2] = points[:, 2].min() + np.cos(cone)*span + np.sin(cone)*points[:, 0]
    # Recover the BR rotor phase from its actual outer wall patches.
    wall_points = np.concatenate(walls)
    radius = np.linalg.norm(wall_points, axis=1)
    tips = wall_points[radius > .99*radius.max()]
    phase = np.angle(np.mean(np.exp(3j*np.arctan2(tips[:, 0], tips[:, 1])))) / 3
    tip = points[points[:, 2] > .99*points[:, 2].max()]
    phase -= np.arctan2(tip[:, 1].mean(), tip[:, 2].mean())
    faces = blade.faces.reshape(-1, 4)[:, 1:]
    surfaces = []
    for angle in phase + np.arange(3)*2*np.pi/3:
        y, z = points[:, 1], points[:, 2]
        projected = np.column_stack((np.cos(angle)*y + np.sin(angle)*z,
                                     -np.sin(angle)*y + np.cos(angle)*z))
        surfaces.append(projected[faces] / settings.geometry_diameter)
    if root_axis is not None:
        # Rotate the complete displayed section about the hub, keeping the STL
        # registered to the grid. Phase is the nominal BR blade-root direction.
        root_axis = np.asarray(root_axis, dtype=float)
        if root_axis.shape != (2,) or not np.isfinite(root_axis).all() or np.linalg.norm(root_axis) == 0:
            raise ValueError('Expected a finite, nonzero rotor-plane root axis')
        angle = np.arctan2(root_axis[0], root_axis[1]) - phase
        rotation = np.array([[np.cos(angle), np.sin(angle)],
                             [-np.sin(angle), np.cos(angle)]])
        segments = [piece @ rotation.T for piece in segments]
        surfaces = [piece @ rotation.T for piece in surfaces]
    return dict(segments=segments, surfaces=surfaces)


def plot_data(ax, data, settings):
    plot_section(ax, data, settings)
