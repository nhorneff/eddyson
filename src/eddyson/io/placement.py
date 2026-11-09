"""Read saved turbine layout tables."""
from pathlib import Path
import numpy as np

def read_turbine_position_file(turbine_positions_path: Path, turbine_index: int = 0):
    turbine_positions = np.genfromtxt(turbine_positions_path, comments="#", delimiter=",")
    turbine_positions = np.atleast_2d(turbine_positions)
    if turbine_index >= turbine_positions.shape[0]:
        raise IndexError(
            f"turbine_index={turbine_index} is out of range for {turbine_positions_path} "
            f"with {turbine_positions.shape[0]} turbine(s)."
        )
    return np.asarray(turbine_positions[turbine_index, 1:4], dtype=float)
