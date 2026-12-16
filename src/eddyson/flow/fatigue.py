"""Damage-equivalent load ranges from native structural load histories."""
import numpy as np


def damage_equivalent_load(time, load, exponent, equivalent_frequency=1.0):
    """ASTM rainflow DEL = (sum(n * range**m)/(f_eq * T))**(1/m).

    Return a load range in the input units, without a mean-stress correction.
    Equivalent frequency is in Hz and is unrelated to the output sample rate.
    This requires WETB; import it only when a fatigue calculation is requested.
    """
    time, load = np.asarray(time, float), np.asarray(load, float)
    if (time.ndim != 1 or load.shape != time.shape or len(time) < 3
            or not np.isfinite([time, load]).all() or np.any(np.diff(time) <= 0)
            or not np.isfinite([exponent, equivalent_frequency]).all()
            or exponent <= 0 or equivalent_frequency <= 0):
        raise ValueError('Require finite increasing times, matched loads, and positive m and equivalent frequency')
    if np.ptp(load) == 0:
        return 0.0
    from wetb.fatigue_tools.fatigue import eq_load
    from wetb.fatigue_tools.rainflowcounting.rainflowcount import rainflow_astm
    cycles = equivalent_frequency * (time[-1] - time[0])
    return float(np.asarray(eq_load(load, m=[exponent], neq=[cycles], rainflow_func=rainflow_astm)).item())
