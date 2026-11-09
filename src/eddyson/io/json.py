"""Strict JSON files, including NumPy scalars and path values."""

from pathlib import Path
import json

import numpy as np

from .files import write_text


def _encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, values):
    text = json.dumps(values, indent=2, allow_nan=False, ensure_ascii=False, default=_encode)
    return write_text(path, text + "\n")
