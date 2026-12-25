"""Geometry containers and plotting for simulation domains."""

from collections.abc import Sequence
from itertools import product

import numpy as np


class DomainGeometry:
    def __init__(self, bounds, turbine_position):
        self.bounds = np.asarray(bounds, dtype=float)
        self.turbine_position = np.asarray(turbine_position, dtype=float)


class RefinementGeometry:
    def __init__(self, *bounds: Sequence[Sequence[float]]):
        self.bounds = tuple(np.asarray(box, dtype=float) for box in bounds)


def _plot_box(ax, bounds, color, alpha):
    corners = np.array(list(product(*bounds)))
    edges = [
        (0, 1), (0, 2), (0, 4),
        (3, 1), (3, 2), (3, 7),
        (5, 1), (5, 4), (5, 7),
        (6, 2), (6, 4), (6, 7),
    ]
    for start, end in edges:
        ax.plot3D(*zip(corners[start], corners[end]), color=color, alpha=alpha)


def create_domain_figure(domain: DomainGeometry, refinements: RefinementGeometry):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    _plot_box(ax, domain.bounds, "black", 0.8)
    for index, bounds in enumerate(refinements.bounds):
        _plot_box(ax, bounds, "tab:blue", 0.9)
        center = bounds.mean(axis=1)
        ax.text(*center, f"R{index + 1}", color="tab:blue")

    turbine_x, turbine_y, turbine_z = domain.turbine_position
    ax.scatter(turbine_x, turbine_y, turbine_z, color="tab:red", s=35)
    ax.text(turbine_x, turbine_y, turbine_z, " turbine")

    angle = np.linspace(0, 2 * np.pi, 100)
    rotor_radius = np.min(np.diff(domain.bounds, axis=1)) * 0.04
    rotor_y = turbine_y + rotor_radius * np.cos(angle)
    rotor_z = turbine_z + rotor_radius * np.sin(angle)
    rotor_x = np.full_like(angle, turbine_x)
    ax.plot3D(rotor_x, rotor_y, rotor_z, color="tab:red")

    span = np.diff(domain.bounds, axis=1).ravel()
    ax.set_box_aspect(span)
    ax.set(xlabel="x", ylabel="y", zlabel="z")
    ax.view_init(elev=18, azim=-58)
    fig.tight_layout()
    return fig
