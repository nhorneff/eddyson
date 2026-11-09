"""Time-series statistics: equal-revolution averages and amplitude spectra."""
import numpy as np


def time_weights(times):
    """Trapezoidal averaging weights for strictly increasing physical seconds."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Need at least two finite, strictly increasing sample times")
    intervals = np.diff(times)
    return np.r_[intervals[0], intervals[:-1] + intervals[1:], intervals[-1]] / (2*(times[-1]-times[0]))


def relative_difference_percent(value, reference):
    """Signed percentage relative to the reference; undefined for an exactly zero reference."""
    return 100 * (value - reference) / reference if reference != 0 else None


def time_window_means(time, values, window):
    """Means in consecutive time windows, with exact piecewise-linear integration."""
    time, values = np.asarray(time, dtype=float), np.asarray(values, dtype=float)
    if (time.ndim != 1 or values.shape != time.shape or len(time) < 2 or window <= 0
            or not np.isfinite(window) or not np.isfinite(time).all()
            or not np.isfinite(values).all() or np.any(np.diff(time) <= 0)):
        raise ValueError('Window means require finite increasing timestamps, finite scalars and a positive window')
    cumulative = np.r_[0., np.cumsum(np.diff(time) * (values[1:]+values[:-1])/2)]
    left, previous_left = time-window, time-2*window
    boundaries = np.concatenate([left, previous_left])
    index = np.clip(np.searchsorted(time, boundaries, side='right')-1, 0, len(time)-2)
    delta = boundaries-time[index]
    integral = cumulative[index] + delta*values[index] + delta**2/2 * np.diff(values)[index]/np.diff(time)[index]
    integral[boundaries < time[0]] = np.nan
    current = (cumulative-integral[:len(time)]) / window
    previous = (integral[:len(time)]-integral[len(time):]) / window
    return current, previous


def azimuthal_statistics(time, azimuth, values, revolutions=10, points=361):
    time, azimuth, values = map(lambda x: np.asarray(x, dtype=float), (time, azimuth, values))
    if time.ndim != 1 or azimuth.shape != time.shape or values.shape[0] != len(time):
        raise ValueError('Time, blade azimuth and values must share their sample dimension')
    if len(time) < 3 or not all(np.isfinite(x).all() for x in (time, azimuth, values)):
        raise ValueError('Phase averaging requires finite time series with at least three samples')
    if np.any(np.diff(time) <= 0) or revolutions < 1 or points < 2:
        raise ValueError('Time must increase; revolutions and azimuth grid must be positive')
    phase = np.rad2deg(np.unwrap(np.deg2rad(azimuth)))
    if np.any(np.diff(phase) <= 0):
        raise ValueError('Blade azimuth must increase without stops or reversals')
    end = np.floor((phase[-1] + 1e-8) / 360) * 360
    start = end - revolutions * 360
    if start < phase[0] - 1e-8:
        raise ValueError(f'Need {revolutions} complete revolutions bounded by 0-degree crossings')
    grid = np.linspace(0, 360, points)
    sample_phases = start + np.arange(revolutions)[:, None] * 360 + grid
    matrix = values[:, None] if values.ndim == 1 else values
    samples = np.stack([np.interp(sample_phases, phase, column) for column in matrix.T], axis=-1)
    # Population SD of the selected revolutions, not standard error of the mean.
    return grid, samples.mean(axis=0), samples.std(axis=0, ddof=0)


def spectrum(time, signal):
    """One-sided Hann-windowed amplitude spectrum; zero padding is not resolution."""
    dt = float(np.median(np.diff(time)))
    if len(time) < 16 or not np.allclose(np.diff(time), dt, rtol=1e-5, atol=1e-9):
        raise ValueError('Spectrum requires at least 16 uniformly spaced samples')
    window = np.hanning(len(time))
    amplitude = 2*np.abs(np.fft.rfft((signal - np.mean(signal))*window))/window.sum()
    amplitude[0] /= 2
    if len(time) % 2 == 0:
        amplitude[-1] /= 2
    return np.fft.rfftfreq(len(time), dt), amplitude


def angle_comparison_rows(groups, quantity):
    """Keep each angle/repetition separate in scalar or tip-deflection comparisons."""
    components = (('edgewise', 1), ('flapwise', 0), ('torsional', 2)) if quantity == 'deflections' else ((quantity, None),)
    rows = []
    for group in groups:
        for pair in group['pairs']:
            row = dict(study=group['name'], parameter=group['parameter'],
                       wind_speed_m_s=group['wind_speed'], stiff_turbine=group['stiff'],
                       yaw_in_deg=pair['yaw_in_deg'], tilt_in_deg=pair['tilt_in_deg'],
                       angle_deg=pair['angle_deg'], repeat=pair['repeat'])
            for name, column in components:
                hawc2, vf_al = [float(pair[solver]['values'][-1, column]) if column is not None
                               else pair[solver][quantity] for solver in ('hawc2', 'vf_al')]
                row[name] = dict(hawc2=hawc2, vf_al=vf_al,
                                 relative_difference_percent=relative_difference_percent(vf_al, hawc2))
            rows.append(row)
    return rows
