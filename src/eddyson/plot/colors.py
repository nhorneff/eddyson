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
