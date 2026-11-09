"""Common revolution selection and time averaging for BEM and LES."""

import numpy as np
import pandas as pd


def rotor_history(history):
    """Return one rotor row per time without counting repeated blade rows."""
    return history.groupby("time", as_index=False).first()


def last_revolution(history, revolutions, blade, azimuth_step):
    """Periodically interpolate one blade's final revolution onto 0–360 degrees."""
    selected = history[(history["blade"] == blade)
                       & (history["rotation"] > revolutions - 1)
                       & (history["rotation"] <= revolutions + 1e-6)]
    azimuth = np.linspace(0, 360, round(360 / azimuth_step) + 1)
    result = pd.DataFrame({"azimuth": azimuth})
    for name in ["wx", "wy", "alpha", "vrel", "pn", "pt"]:
        result[name] = np.interp(azimuth, selected["azimuth"], selected[name], period=360)
    return result


def average_coefficients(history, *, period, revolutions, average_revolutions, density, velocity, area):
    """Time-average Cp and CT over complete final revolutions, including boundaries.

    Use trapezoidal integration and interpolated endpoints rather than a
    sample average, since LES samples need not coincide with a full rotation.
    """
    rotor = rotor_history(history)
    end = revolutions * period
    start = end - average_revolutions * period
    times = np.r_[start, rotor.loc[(rotor.time > start) & (rotor.time < end), "time"], end]
    result = {}
    for name in ["cp", "ct"]:
        values = np.interp(times, rotor.time, rotor[name])
        result[name] = np.trapezoid(values, times) / (end - start)
    result["power"] = result["cp"] * 0.5 * density * velocity**3 * area
    result["thrust"] = result["ct"] * 0.5 * density * velocity**2 * area
    return result
