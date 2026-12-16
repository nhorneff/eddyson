"""Native actuator output: all blade midplanes and integrated rotor loads."""

from reference_repos.eddyson.src.eddyson.io.json import read_json


import numpy as np
import pandas as pd


def load_les(raw_path, *, blades, points_per_blade, radius, density, velocity, omega, center_z):
    """Read every blade at midspan and integrate Cp/CT over the whole rotor.

    Blade pn/pt/px/py are N/m at the midplane. pxTotal/pyTotal are the actual
    total rotor loads divided by height, so they can be compared with BEM's
    per-unit-span totals. Power and thrust coefficients use swept area 2*R*H.
    Stored azimuth fixes the within-coarse-step timing of native snapshots.
    """
    import pyvista as pv

    metadata = read_json(raw_path / "simulation.json")
    field_names = {
        "azimuth": "azimuthDeg", "wx": "inducedVelocityX", "wy": "inducedVelocityY",
        "alpha": "angleOfAttackDeg", "vrel": "relativeVelocity",
        "pn": "normalLoadPerLength", "pt": "tangentialLoadPerLength",
    }
    count = points_per_blade
    z_center = center_z
    files = sorted((raw_path / "loads").glob("ALM_ID_0_t_*.bin.vtu"),
                   key=lambda path: int(path.name.split("_t_")[1].split(".")[0]))
    rows = []
    for path in files:
        mesh = pv.read(path)
        # Native output precedes the first force evaluation at startup.
        if np.all(mesh["relativeVelocity"] == 0):
            continue
        step = int(path.name.split("_t_")[1].split(".")[0])
        phase = float(mesh["azimuthDeg"][0]) / 360
        rotation = round(step * metadata["deltaT"] / metadata["period"] - phase) + phase
        time = rotation * metadata["period"]
        theta = np.deg2rad(mesh["azimuthDeg"])
        pn = mesh["normalLoadPerLength"]
        pt = mesh["tangentialLoadPerLength"]
        # Every actuator point represents H / pointsPerBlade metres of span.
        px_total = np.sum(pn * np.sin(theta) - pt * np.cos(theta)) / count
        py_total = np.sum(-pn * np.cos(theta) - pt * np.sin(theta)) / count
        ct = px_total / (density * velocity**2 * radius)
        cp = np.sum(pt) / count * omega / (density * velocity**3)
        for blade in range(blades):
            nodes = slice(blade * count, (blade + 1) * count)
            row = {"time": time, "rotation": rotation, "blade": blade + 1}
            for name, field in field_names.items():
                row[name] = np.interp(z_center, mesh.points[nodes, 2], mesh[field][nodes])
            angle = np.deg2rad(row["azimuth"])
            row["px"] = row["pn"] * np.sin(angle) - row["pt"] * np.cos(angle)
            row["py"] = -row["pn"] * np.cos(angle) - row["pt"] * np.sin(angle)
            row.update(px_total=px_total, py_total=py_total, ct=ct, cp=cp)
            rows.append(row)
    history = pd.DataFrame(rows)
    return history
