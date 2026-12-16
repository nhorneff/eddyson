import numpy as np
import pyvista as pv
import pytest
from reference_repos.eddyson.src.eddyson.io import virtualfluids as vf

def test_vf_discovery_sorts_timesteps_and_filters_pieces(tmp_path):
    for level, process, part, timestep in [(0, 0, 0, 100), (1, 0, 0, 10),
                                           (1, 0, 0, 2), (1, 1, 1, 2)]:
        (tmp_path / vf.make_name_binary('hawc2', level, process, part, timestep)).touch()
    assert vf.parse_binary_file_name('unrelated.vtu') is None
    files = vf.get_binary_file_names(tmp_path, prefix='hawc2', level=1, process_id=0)
    assert [vf.parse_timestep(path) for path in files] == [2, 10]
    assert vf.parse_timestep(vf.get_latest_binary_file(tmp_path, prefix='hawc2')) == 100
    level, snapshots = vf.snapshot_files(tmp_path)
    assert level == 1 and list(snapshots) == [2, 10]
    assert len(snapshots[2]) == 2
    with pytest.raises(FileNotFoundError):
        vf.get_latest_binary_file(tmp_path, prefix='missing')

def test_structured_arrays_average_duplicates_and_leave_holes():
    a, b, values, counts = vf.to_structured_grid([0, 0, 1, 0], [0, 0, 1, 1], [2, 4, 8, 6])
    np.testing.assert_array_equal(a, [0, 1])
    np.testing.assert_array_equal(b, [0, 1])
    np.testing.assert_allclose(values, [[3, 6], [np.nan, 8]])
    np.testing.assert_array_equal(counts, [[2, 1], [0, 1]])
