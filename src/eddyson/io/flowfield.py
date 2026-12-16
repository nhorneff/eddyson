"""Load and sample native BR, AL and VF velocity fields for one case directory."""
from collections import defaultdict
from pathlib import Path
from reference_repos.eddyson.src.eddyson.io.paths import vf_path as run_vf_path
from reference_repos.eddyson.src.eddyson.io.paths import input_file

import numpy as np
import pyvista as pv
from reference_repos.eddyson.src.eddyson.io import virtualfluids as read


def sample_case_velocity(raw_path, relative_points, *, br_hub, ellipsys_hub, vf_timestep):
    """Sample BR/AL/VF snapshots at hub-relative points in metres; never extrapolate."""
    from scipy.interpolate import RegularGridInterpolator
    from reference_repos.eddyson.src.eddyson.io.ellipsys import load_velocity, sample_plot3d_velocity

    raw_path = Path(raw_path)
    vf_path = run_vf_path(raw_path / 'coupling')
    relative_points = np.asarray(relative_points, dtype=float)
    if relative_points.ndim != 2 or relative_points.shape[1] != 3 or not np.isfinite(relative_points).all():
        raise ValueError('relative_points must be a finite N x 3 array')
    br_path = raw_path / 'el3d_br'
    restart_file = raw_path / 'el3d_al/grid.RST.01'
    mesh_file = raw_path / 'el3d_al/grid.X3D'
    # sample EL3D-BR using the same cyclic coordinate rotation as the Q plot
    br_velocity = np.full((len(relative_points), 3), np.nan)
    try:
        # Plot (x,y,z) = native (z,x,y); rotate velocity components as well as points.
        br_points = relative_points[:, [1, 2, 0]] + np.asarray(br_hub)
        br_velocity = sample_plot3d_velocity(br_path, br_points)[:, [2, 0, 1]]
        print('EL3D-BR: grid.f snapshot time unavailable; native hub origin '
              f'{br_hub}', flush=True)
    except FileNotFoundError as error:
        print(error)

    # load EllipSys and interpolate components at the exact hub height
    ellipsys_velocity = np.full((len(relative_points), 3), np.nan)
    try:
        centers, velocity, metadata = load_velocity(restart_file, mesh_file)
        ellipsys_center = (np.array([(a[0]+a[-1])/2 for a in centers])
                           if ellipsys_hub is None else np.asarray(ellipsys_hub, dtype=float))
        if ellipsys_center.shape != (3,) or not np.isfinite(ellipsys_center).all():
            raise ValueError('ellipsys_hub must contain three finite coordinates')
        if not centers[2][0] <= ellipsys_center[2] <= centers[2][-1]:
            raise ValueError('EllipSys hub height is outside the cell-centre grid')
        interpolator = RegularGridInterpolator(centers, velocity, bounds_error=False, fill_value=np.nan)
        ellipsys_velocity = interpolator(relative_points + ellipsys_center)
        del interpolator, velocity, centers
        print(f"EllipSys: t={metadata.get('time', 'unknown')} s, z={ellipsys_center[2]:g} m", flush=True)
    except FileNotFoundError as error:
        print(error)

    # select VirtualFluids volumes and the matching hub
    vf_velocity = np.full((len(relative_points), 3), np.nan)
    try:
        files = defaultdict(list)
        for path in read.get_binary_file_names(vf_path / 'fields' if (vf_path / 'fields').is_dir() else vf_path, prefix='hawc2'):
            info = read.parse_binary_file_name(path.name)
            files[info['t'], info['level']].append((path, info))
        if not files:
            raise FileNotFoundError(f'No hawc2 volume snapshots in {vf_path}')
        timestep = max(t for t, _ in files) if vf_timestep is None else vf_timestep
        levels = sorted(level for t, level in files if t == timestep)
        if not levels:
            raise FileNotFoundError(f'No volumes at VF timestep {timestep}')
        vf_center = read.snapshot_hub(
            vf_path, timestep, placement_file=input_file(raw_path / 'coupling', 'turbine_placement.json'))
        print(f'VirtualFluids: step={timestep}, z={vf_center[2]:g} m, levels={levels}', flush=True)

        # sample VirtualFluids at exact hub height, replacing coarse samples with fine ones
        # Never combine refinement coordinates into a single structured mesh.
        probe = pv.PolyData(relative_points + vf_center)
        vf_velocity = np.full((len(relative_points), 3), np.nan)
        for level in levels:
            field = pv.merge([
                read.read_binary_file(path.parent, info['prefix'], level,
                                      info['process_id'], info['part'], timestep)
                for path, info in files[timestep, level]], merge_points=True)
            # Volume outputs use vx1/vx2/vx3; plane probes use vx/vy/vz.
            component_names = read.default_velocity_components
            if any(name not in field.point_data for name in component_names):
                raise ValueError(f'Missing volume velocity components at level {level}')
            sampled = probe.sample(field, pass_point_data=False, pass_cell_data=False)
            components = np.column_stack([read.get_point_array(sampled, name) for name in component_names])
            valid = read.get_point_array(sampled, 'vtkValidPointMask').astype(bool)
            valid &= np.isfinite(components).all(axis=1)
            vf_velocity[valid] = components[valid]
            print(f'VF level {level}: {valid.sum():,}/{len(valid):,} valid samples', flush=True)
            del field, sampled, components
    except FileNotFoundError as error:
        print(error)

    return br_velocity, ellipsys_velocity, vf_velocity
