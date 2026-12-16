"""Known-cycle fatigue ranges, normalization, and invalid input handling."""
import numpy as np
import pytest
from reference_repos.eddyson.src.eddyson.flow.fatigue import damage_equivalent_load


def test_known_closed_cycles_and_scaling():
    time = np.linspace(0, 2, 5)
    load = np.array([0., 2., 0., 2., 0.])
    assert damage_equivalent_load(time, load, 10) == pytest.approx(2)
    assert damage_equivalent_load(time, 3*load, 10) == pytest.approx(6)
    assert damage_equivalent_load(time, load, 4, 2) == pytest.approx(2 / 2**.25)
    assert damage_equivalent_load(time, load+100, 10) == pytest.approx(2)
    assert damage_equivalent_load(time, np.ones(5), 10) == 0


@pytest.mark.parametrize('time,load,m', [([0,0,1],[0,1,0],10),([0,1,2],[0,np.nan,0],10),
                                        ([0,1,2],[0,1],10),([0,1,2],[0,1,0],0)])
def test_invalid_records_fail(time,load,m):
    with pytest.raises(ValueError):damage_equivalent_load(time,load,m)
