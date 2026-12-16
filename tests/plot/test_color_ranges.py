"""Representative velocity scales stay fixed across series and GIF snapshots."""
from concurrent.futures import Future

import numpy as np
import pyvista as pv
import pytest

from reference_repos.eddyson.src.eddyson.plot.colors import fixed_velocity_range
from reference_repos.eddyson.src.eddyson.plot.rotor import gif_velocity_range
from reference_repos.eddyson.src.eddyson.plot.animation import planes


def test_velocity_range_covers_each_series_without_being_set_by_isolated_spikes():
    samples = [np.full(1001, 8.), np.r_[np.full(1000, 12.), 1e6], np.array([np.nan, np.inf])]
    assert fixed_velocity_range(iter(samples), reference_velocity=8) == (0., 15.)
    assert fixed_velocity_range(reversed(samples), reference_velocity=8) == (0., 15.)


@pytest.mark.parametrize("samples,reference,expected", [
    ([np.zeros(10)], 0, (0., 1.)),
    ([], 8, (0., 9.)),
    ([np.array([np.nan])], 8, (0., 9.)),
    ([np.full(10, .008)], .008, (0., .009)),
])
def test_empty_constant_and_small_velocity_scales(samples, reference, expected):
    np.testing.assert_allclose(fixed_velocity_range(samples, reference_velocity=reference), expected)


@pytest.mark.parametrize("samples,reference", [([], 0), ([[-1, 2]], 8), ([[1]], -1)])
def test_invalid_or_unavailable_velocity_scales_are_rejected(samples, reference):
    with pytest.raises(ValueError):
        fixed_velocity_range(samples, reference_velocity=reference)


@pytest.mark.parametrize("quantity,expected", [("qcriterion", (0., 15.)), ("velocity", (0., 6.))])
def test_gif_range_samples_every_tsr_and_uses_the_displayed_quantity(tmp_path, monkeypatch, quantity, expected):
    from reference_repos.eddyson.src.eddyson.plot import rotor

    runs = []
    for series, q_speed in enumerate((2., 12.)):
        snapshots = {}
        for step in range(9):
            blocks = pv.MultiBlock()
            for key, speed in [("qcriterion", q_speed if step == 4 else 1.),
                               ("z_midplane", 5.), ("x_0", 5.), ("x_1", 5.), ("x_2", 5.)]:
                block = pv.PolyData(np.column_stack((np.arange(1001), np.zeros((1001, 2)))))
                block["velocity_magnitude"] = np.r_[np.full(1000, speed), 1e6]
                blocks[key] = block
            path = tmp_path / f"run_{series}_{step}.vtm"
            blocks.save(path)
            snapshots[step] = [path]
        runs.append(dict(snapshots=snapshots))
    read, paths = rotor.pv.read, []

    def capture(path):
        paths.append(path)
        return read(path)

    monkeypatch.setattr(rotor.pv, "read", capture)
    steps = np.repeat(np.arange(9)[:, None], 2, axis=1)
    assert gif_velocity_range(runs, steps, {}, quantity, reference_velocity=1) == expected
    assert len(paths) == 10  # Five evenly spaced snapshots of each TSR.
    assert all(tmp_path / f"run_{series}_4.vtm" in paths for series in (0, 1))


@pytest.mark.parametrize("quantity,key,values,expected", [
    ("velocity", "u_mag", [8., 2.], (0., 9.)),
    ("pressure", "p", [12., -5.], (-12., 12.)),
])
def test_plane_pipeline_uses_all_timesteps_in_one_fixed_range(tmp_path, monkeypatch, quantity, key, values, expected):
    tasks = []

    class Executor:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, task):
            tasks.append(task)
            future = Future()
            future.set_result(str(task[3]))
            return future

    monkeypatch.setattr(planes, "ProcessPoolExecutor", Executor)
    pipeline = planes.animation_pipeline(colormaps={"velocity": "viridis", "diverging": "coolwarm"})
    data = [dict(plane_kind="zplane", timestep=step, prefix="plane", coord_a=np.array([0., 1.]),
                 coord_b=np.array([0., 1.]), axis_a=0, axis_b=1, normal_axis=2, normal_coord=0.,
                 **{key: np.full((2, 2), value)}) for step, value in enumerate(values)]
    assert pipeline._create_snapshots_from_flowvars(data, tmp_path, quantity=quantity)
    assert len(tasks) == 2
    assert [task[5:7] for task in tasks] == [expected, expected]
