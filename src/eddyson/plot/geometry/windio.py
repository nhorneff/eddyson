"""Build blade sections from windIO in HAWC2 blade-body coordinates."""
from pathlib import Path

import numpy as np
import pyvista as pv
import yaml


def blade_geometry(path, node_z, section_fractions):
    """Return the windIO surface, half-chord centers and aerodynamic chord axes.

    windIO (x,y,z) maps to HAWC2 (y,x,z) with the chord coordinate reversed.
    section_offset_y measures LE distance from the reference axis. Rotate the
    section around that axis before shifting to c/2; the reference axis itself
    is not generally HAWC2's half-chord centerline. windIO twist is the negative
    of the HTC c2_def angle. All lengths remain in metres, without span scaling.
    """
    document = yaml.safe_load(Path(path).read_text())
    blade = document['components']['blade']
    shape = blade['outer_shape']
    axis = blade.get('reference_axis', shape.get('reference_axis'))
    if axis is None:
        raise ValueError('windIO blade requires a reference_axis')
    profiles = {profile['name']: profile['coordinates'] for profile in document['airfoils']}
    stations = shape['airfoils']
    profile_s = np.array([station['spanwise_position'] for station in stations])
    if np.any(np.diff(profile_s) <= 0):
        raise ValueError('windIO airfoil stations must increase from root to tip')
    # Common LE/TE sampling preserves chord endpoints when blending different airfoils.
    x = (1 + np.cos(np.linspace(0, np.pi, 81))) / 2
    profile_x = np.r_[x, x[-2::-1]]
    profile_y = []
    for station in stations:
        coordinates = profiles[station['name']]
        px, py = np.asarray(coordinates['x'], dtype=float), np.asarray(coordinates['y'], dtype=float)
        leading = np.argmin(px)
        upper = np.interp(x, px[:leading + 1][::-1], py[:leading + 1][::-1])
        lower = np.interp(x[-2::-1], px[leading:], py[leading:])
        profile_y.append(np.r_[upper, lower])
    profile_y = np.asarray(profile_y)
    z = np.asarray(axis['z']['values'])
    grid = np.asarray(axis['z']['grid'])
    node_z = np.asarray(node_z)
    if (node_z.ndim != 1 or len(node_z) < 3 or not np.isfinite(node_z).all()
            or np.any(np.diff(node_z) <= 0) or np.any(np.diff(z) <= 0)):
        raise ValueError('Blade nodes and windIO span coordinates must increase root to tip')
    if node_z[0] < z[0] - .05 or node_z[-1] > z[-1] + .05:
        raise ValueError('Archived HTC span is incompatible with the selected windIO blade')
    node_s = np.interp(node_z, z, grid)
    fractions = np.asarray(section_fractions)
    if fractions.ndim != 1 or not len(fractions) or np.any((fractions <= 0) | (fractions >= 1)) or not np.isfinite(fractions).all():
        raise ValueError('Airfoil section fractions must lie strictly between root and tip')
    surface_s = np.unique(np.r_[grid, shape['chord']['grid'], profile_s])
    requested = np.r_[surface_s, node_s, fractions]

    def interpolate(field):
        return np.interp(requested, field['grid'], np.asarray(field['values'], dtype=float))

    reference = np.column_stack([-interpolate(axis['y']), interpolate(axis['x']), interpolate(axis['z'])])
    # Frames follow the prebent reference axis; this also retains section z offsets.
    tangent = np.column_stack([np.interp(requested, grid, np.gradient(
        sign * np.interp(grid, axis[name]['grid'], axis[name]['values']), grid))
        for name, sign in (('y', -1), ('x', 1), ('z', 1))])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    chord_axis = np.array([1., 0, 0]) - tangent[:, :1] * tangent
    chord_axis /= np.linalg.norm(chord_axis, axis=1)[:, None]
    normal = np.cross(tangent, chord_axis)
    twist = np.radians(interpolate(shape['twist']))
    direction = np.cos(twist)[:, None] * chord_axis + np.sin(twist)[:, None] * normal
    thickness = -np.sin(twist)[:, None] * chord_axis + np.cos(twist)[:, None] * normal
    chord = interpolate(shape['chord'])
    offset = interpolate(shape['section_offset_y'])
    centers = reference + (offset - .5 * chord)[:, None] * direction
    foil_y = np.column_stack([np.interp(requested, profile_s, column) for column in profile_y.T])
    surface = (reference[:, None, :] + (offset[:, None] - chord[:, None] * profile_x)[:, :, None] * direction[:, None, :]
               + (chord[:, None] * foil_y)[:, :, None] * thickness[:, None, :])
    surface_end, node_end = len(surface_s), len(surface_s) + len(node_s)
    mesh = pv.StructuredGrid(*(surface[:surface_end, :, component] for component in range(3))).extract_surface().triangulate()
    return dict(mesh=mesh, centers=centers[surface_end:node_end], chord=chord[surface_end:node_end],
                chord_direction=direction[surface_end:node_end], sections=surface[node_end:],
                section_centers=centers[node_end:],
                section_c34=centers[node_end:] - .25 * chord[node_end:, None] * direction[node_end:])
