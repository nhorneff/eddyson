"""EllipSys Cartesian domain and contiguous finest-spacing region."""
import numpy as np
from reference_repos.eddyson.src.eddyson.plot.mesh.ellipsys_line import load_data
from reference_repos.eddyson.src.eddyson.plot.domain.plot import plot_domain, box_curves


def finest_bounds(coordinates):
    widths = np.diff(coordinates)
    indices = np.flatnonzero(np.isclose(widths, widths.min(), rtol=1e-5, atol=1e-8))
    if np.any(np.diff(indices) != 1):
        raise ValueError('Minimum-spacing cells must form one contiguous region per axis')
    return float(coordinates[indices[0]]), float(coordinates[indices[-1] + 1])


def postprocess_data(edges, settings):
    bounds = np.array([(a[0], a[-1]) for a in edges])
    center = bounds.mean(axis=1)
    fine = (np.array([finest_bounds(a) for a in edges]) - center[:, None]) / settings.geometry_diameter
    bounds = (bounds - center[:, None]) / settings.geometry_diameter
    return dict(outer=box_curves(bounds), inner=[box_curves(fine)], bounds=bounds)


def plot_data(ax, data, settings):
    plot_domain(ax, data, settings)
