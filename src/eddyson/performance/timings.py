"""Read saved timers and compare equivalent simulation work."""
import numpy as np


def read_timings(path):
    """Read JSON timer samples, including historical Python-literal files."""
    import ast
    import json
    from pathlib import Path

    text = Path(path).read_text(encoding="utf-8")
    try:
        samples = json.loads(text)
    except json.JSONDecodeError:
        samples = ast.literal_eval(text)
    if not isinstance(samples, dict):
        raise ValueError(f"Expected named timing samples in {path}")
    return samples

def timing_total(timings, category):
    """Missing timers are unavailable, never zero measurements."""
    samples = np.asarray(timings.get(category, []), dtype=float)
    if samples.size == 0:
        return None
    if samples.ndim != 1 or not np.all(np.isfinite(samples)) or np.any(samples < 0):
        raise ValueError(f'Invalid timing samples: {category}')
    return float(samples.sum())

def require_matching(runs, keys):
    """Reject unequal simulation work rather than compare misleading raw times."""
    if not runs:
        return
    reference = runs[0]['metadata']
    for run in runs:
        for key in keys:
            value, expected = run['metadata'][key], reference[key]
            if not np.isfinite(value) or not np.isclose(value, expected, rtol=1e-8, atol=1e-10):
                raise ValueError(f'Comparison requires matching {key}: {run["path"]}')
