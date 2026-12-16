import numpy as np
import pyvista as pv
import pytest

from reference_repos.eddyson.src.eddyson.io.virtualfluids import pressure, snapshot_files


def test_pressure_requires_an_explicit_density_convention():
    field = pv.PolyData(np.array([[0., 0, 0], [1, 0, 0]]))
    field["rho"] = [.012, -.012]
    with pytest.raises(ValueError, match="convention explicitly"):
        pressure(field)
    np.testing.assert_allclose(pressure(field, source="probe_density", velocity_ratio=30), [3.6, -3.6])
    np.testing.assert_allclose(pressure(field, source="volume_density"), [.012, -.012])
    field["press"] = [5., 6.]
    np.testing.assert_allclose(pressure(field), [5, 6])


def test_snapshot_prefix_is_generic_and_missing_parts_are_detected(tmp_path):
    for step, process in [(2, 0), (2, 1), (10, 0)]:
        (tmp_path / f"example_bin_lev_2_ID_{process}_Part_0_t_{step}.vtk.bin.vtu").touch()
    level, snapshots = snapshot_files(tmp_path, prefix="example")
    assert level == 2 and list(snapshots) == [2, 10]
    with pytest.raises(ValueError, match="Incomplete MPI"):
        snapshot_files(tmp_path, prefix="example", require_complete=True)
