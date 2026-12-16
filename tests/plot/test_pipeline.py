import numpy as np
import pyvista as pv
import pytest
from reference_repos.eddyson.src.eddyson.io import virtualfluids as vf

from reference_repos.eddyson.src.eddyson.plot.animation.planes import animation_pipeline
from reference_repos.eddyson.src.eddyson.plot.animation.gif import _build_gif_durations_ms

def test_plane_piece_loading_and_quantities(tmp_path):
    from PIL import Image

    plane = pv.ImageData(dimensions=(3, 3, 1)).cast_to_unstructured_grid()
    x, y, z = plane.points.T
    for name, values in {'vx': -y, 'vy': x, 'vz': z*0, 'pressure': x + y,
                         'vx_var': x*0 + 2, 'vy_var': x*0 + 4, 'vz_var': x*0 + 6}.items():
        plane[name] = values
    directory = tmp_path / 'zplane'
    directory.mkdir()
    path = directory / vf.make_name_binary('z_plane', 0, 0, 0, 10)
    plane.save(path)
    info = vf.parse_binary_file_name(path.name)
    key, fields = vf._load_plane_group(('zplane', 'z_plane', 10, [(path, info)], True, True, True))
    assert key == ('zplane', 'z_plane', 10)
    np.testing.assert_allclose(fields['u_mag'], np.hypot(*np.meshgrid([0, 1, 2], [0, 1, 2])))
    np.testing.assert_allclose(fields['tke'], 6)
    np.testing.assert_allclose(fields['p'], np.add.outer([0, 1, 2], [0, 1, 2]))
    assert fields['pressure_kinds'] == ['pressure']
    plane['vx'] = -2*y
    plane['vy'] = 2*x
    plane['pressure'] = 2*(x+y)
    plane['vx_var'] = x*0 + 4
    plane.save(directory / vf.make_name_binary('z_plane', 0, 0, 0, 20))
    pipeline = animation_pipeline(colormaps=dict(velocity='viridis', diverging='coolwarm'))
    pipeline.init(True, True, True, True, max_workers=1, log=lambda message: None)
    quantities = pipeline.compute_flowvars(tmp_path)
    for entry in quantities['vorticity']:
        np.testing.assert_allclose(entry['omega_n'], entry['timestep'] / 5)
    assert all(pipeline.compute_snapshots(tmp_path / 'snapshots', quantities).values())
    gifs = pipeline.create_gif_from_snapshots(tmp_path / 'snapshots', tmp_path / 'gifs')
    assert len(gifs) == 4
    for path in gifs:
        with Image.open(path) as image:
            assert image.n_frames == 2

def test_gif_timing_preserves_gaps_and_total_duration():
    durations = _build_gif_durations_ms([0, 1, 4], frame_interval_s=.033,
                                        default_frame_duration_ms=80, min_frame_ms=34)
    assert durations == [30, 100, 10]
