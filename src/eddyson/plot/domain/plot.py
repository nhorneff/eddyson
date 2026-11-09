"""Common physical projection for domain boundaries and refinement regions."""
from itertools import product
import numpy as np
from matplotlib.collections import LineCollection


def box_curves(bounds):
    curves = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sides in product((0, 1), repeat=2):
            start = bounds[:, 0].copy()
            for i, side in zip(other, sides):
                start[i] = bounds[i, side]
            end = start.copy()
            end[axis] = bounds[axis, 1]
            curves.append(np.array([start, end]))
    return curves


def plot_domain(ax, data, settings):
    projection = np.asarray(settings.domain_projection)
    ax.add_collection(LineCollection([curve @ projection.T for curve in data['outer']],
                      colors=settings.domain_color, linewidths=settings.domain_linewidth))
    for curves in data['inner']:
        ax.add_collection(LineCollection([curve @ projection.T for curve in curves],
                          colors=settings.domain_refinement_color,
                          linewidths=settings.domain_linewidth))
    for angle in np.deg2rad([0, 120, 240]):
        blade = np.array([[0, 0, 0], [0, .5*np.sin(angle), .5*np.cos(angle)]])
        ax.plot(*(blade @ projection.T).T, color=settings.geometry_rotor_color,
                lw=settings.geometry_rotor_linewidth)
    lengths = np.ptp(data['bounds'], axis=1)
    ax.text(.5, .02, r'$L_x,L_y,L_z$ / D' + '\n' + ', '.join(f'{v:.1f}' for v in lengths),
            transform=ax.transAxes, ha='center', va='bottom', fontsize=settings.font_size)
    ax.set_axis_off()
    ax.set_aspect('equal', adjustable='box')
