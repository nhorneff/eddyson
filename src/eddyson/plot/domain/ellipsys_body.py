"""Actual blade-resolved far-field boundary patches; no inferred refinement box."""
import numpy as np
from reference_repos.eddyson.src.eddyson.plot.mesh.ellipsys_body import load_data, boundary_curves
from reference_repos.eddyson.src.eddyson.plot.domain.plot import plot_domain


def postprocess_data(data, settings):
    curves = boundary_curves(data, {'inlet', 'outlet', 'symmetry'}, np.asarray(settings.qcriterion_br_hub))
    curves = [curve / settings.geometry_diameter for curve in curves]
    # Include extrema inside curved faces, not only their perimeter curves.
    low = np.min([mesh.points.min(0) for mesh in data['blocks']], axis=0)
    high = np.max([mesh.points.max(0) for mesh in data['blocks']], axis=0)
    bounds = (np.column_stack((low, high)) - np.asarray(settings.qcriterion_br_hub)[:, None])
    return dict(outer=curves, inner=[], bounds=bounds[[2, 0, 1]] / settings.geometry_diameter)


def plot_data(ax, data, settings):
    plot_domain(ax, data, settings)
