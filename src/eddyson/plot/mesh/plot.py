"""Shared geometry operations and rotor-plane plotting; no import-time I/O."""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection


def section_segments(mesh, x_plane):
    section = mesh.slice(normal='x', origin=(x_plane, 0, 0))
    if not section.n_cells:
        return np.empty((0, 2, 2))
    edges = section.extract_all_edges()
    lines = edges.lines.reshape(-1, 3)
    if not np.all(lines[:, 0] == 2):
        raise ValueError('Expected two-point section edges')
    return np.asarray(edges.points[lines[:, 1:], 1:], dtype=float)


def subsample_grid_lines(segments, stride):
    """Thin Cartesian lines without constructing edges across refinement gaps."""
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError('Mesh stride must be a positive integer')
    if stride == 1:
        return segments
    keep = np.zeros(len(segments), dtype=bool)
    aligned = np.zeros(len(segments), dtype=bool)
    for axis in range(2):
        parallel = segments[:, 0, axis] == segments[:, 1, axis]
        aligned |= parallel
        values, inverse = np.unique(segments[parallel, 0, axis], return_inverse=True)
        selected = np.zeros(len(values), dtype=bool)
        selected[::stride] = True
        if len(values):
            selected[-1] = True
        keep[parallel] |= selected[inverse]
    return segments[keep | ~aligned]


def plot_section(ax, data, settings):
    for segments in data['segments']:
        ax.add_collection(LineCollection(segments, colors=settings.mesh_color,
                          linewidths=settings.mesh_linewidth, rasterized=True))
    for surface in data.get('surfaces', []):
        ax.add_collection(PolyCollection(surface, facecolors=settings.geometry_rotor_color,
                          edgecolors='none', rasterized=True, zorder=5))
    if 'walls' in data:
        ax.add_collection(LineCollection(data['walls'], colors=settings.geometry_rotor_color,
                          linewidths=settings.geometry_rotor_linewidth, rasterized=True))
    if 'nodes' in data:
        ax.scatter(*data['nodes'].T, s=settings.mesh_node_size,
                   color=settings.geometry_rotor_color, edgecolors='none', zorder=5)
    ax.set(xlim=settings.mesh_window_D, ylim=settings.mesh_window_D,
           xlabel=r'$y/D$', ylabel=r'$z/D$')
    ax.grid(False)
    ax.tick_params(direction='in')
    ax.set_aspect('equal', adjustable='box')
