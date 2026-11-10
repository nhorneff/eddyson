"""Shared colormaps, loaded from packaged ParaView color-map assets."""

from importlib.resources import files
import json

import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def colormap(name="asmuth"):
    if name != "asmuth":
        raise ValueError(f"Unknown colormap: {name}")
    palette = json.loads(files("eddyson.plot").joinpath("assets/asmuth.json").read_text())[0]
    points = np.asarray(palette["RGBPoints"]).reshape(-1, 4)
    positions = (points[:, 0] - points[0, 0]) / (points[-1, 0] - points[0, 0])
    return LinearSegmentedColormap.from_list(palette["Name"], list(zip(positions, points[:, 1:])))


velocity_colormap = colormap()


def fixed_velocity_range(samples, *, reference_velocity=0.0, percentile=99.0):
    """One speed scale: zero to the largest finite per-sample percentile plus 5%.

    Use representative snapshots from every compared series. The inflow/reference
    speed is a floor for the upper limit; isolated extrema do not set the scale.
    Round upward to a readable tick bound. Empty samples need a positive reference;
    a measured all-zero field uses 0..1 to keep normalization nondegenerate.
    """
    from matplotlib.ticker import MaxNLocator

    if not np.isfinite(reference_velocity) or reference_velocity < 0 or not 0 < percentile <= 100:
        raise ValueError("Use a finite nonnegative reference velocity and 0 < percentile <= 100")
    upper, observed = float(reference_velocity), False
    for sample in samples:
        values = np.asarray(sample, dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            if np.any(values < 0):
                raise ValueError("Velocity magnitudes must be nonnegative")
            upper = max(upper, float(np.percentile(values, percentile)))
            observed = True
    if not observed and upper == 0:
        raise ValueError("No finite velocity magnitudes or positive reference velocity")
    if upper == 0:
        return 0.0, 1.0
    return 0.0, float(MaxNLocator(nbins=3).tick_values(0, upper * 1.05)[-1])
