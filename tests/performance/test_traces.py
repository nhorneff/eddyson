import numpy as np
import pytest

from reference_repos.eddyson.src.eddyson.performance.power import energy_kwh, read_power_trace
from reference_repos.eddyson.src.eddyson.performance.timings import read_timings


def test_measured_energy_uses_irregular_physical_sample_times(tmp_path):
    path = tmp_path / "power.csv"
    path.write_text("elapsed_s,power_w,energy_kwh\n0,10,0\n1,20,0\n3,40,0\n")
    time, power = read_power_trace(path)
    assert energy_kwh(time, power) == pytest.approx(75 / 3_600_000)
    with pytest.raises(ValueError):
        energy_kwh([0, 1, 1], [10, 20, 30])


def test_timer_reader_supports_json_and_historical_literals(tmp_path):
    path = tmp_path / "timing.json"
    for text in ('{"run": [1, 2]}', "{'run': [1, 2]}"):
        path.write_text(text)
        assert read_timings(path) == {"run": [1, 2]}
