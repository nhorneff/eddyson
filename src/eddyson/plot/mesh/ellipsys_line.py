"""Cartesian EllipSys mesh loader, rotor-plane processing and plotting."""
import numpy as np
from reference_repos.eddyson.src.eddyson.io.ellipsys import read_mesh
from reference_repos.eddyson.src.eddyson.plot.mesh.plot import plot_section


def load_data(mesh_file):
    # Reuse the validated X3D reader used by the flow comparison.
    _, _, edges, _ = read_mesh(mesh_file)
    return edges


def postprocess_data(edges, settings):
    center = np.array([(a[0] + a[-1]) / 2 for a in edges])
    axes = [(a - c) / settings.geometry_diameter for a, c in zip(edges, center)]
    if not axes[0][0] <= settings.mesh_plane_x_D <= axes[0][-1]:
        raise ValueError('Requested section is outside the EllipSys mesh')
    low, high = settings.mesh_window_D
    segments = []
    for axis in (1, 2):
        values = axes[axis]
        selected = values[np.unique(np.r_[np.arange(0, len(values), settings.mesh_stride), len(values)-1])]
        for value in selected[(selected >= low) & (selected <= high)]:
            segments.append([[value, low], [value, high]] if axis == 1
                            else [[low, value], [high, value]])
    return dict(segments=[np.asarray(segments)])


def plot_data(ax, data, settings):
    plot_section(ax, data, settings)
