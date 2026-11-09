"""GIF frame encoding and duration quantization."""
from __future__ import annotations

import numpy as np
from PIL import Image

_gif_time_quantum_ms = 10
_gif_min_frame_ms = 20  # Browsers expand delays of 10 ms or less to 100 ms.


def physical_gif_durations_ms(times, speedup):
    """Quantize physical-time delays with a browser-safe 20 ms minimum."""
    times = np.asarray(times, dtype=float)
    if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.isfinite(speedup) or speedup <= 0):
        raise ValueError('GIF needs at least two increasing physical times and a positive finite speedup')
    intervals = np.diff(times) / speedup
    return _quantize_gif_intervals_ms(intervals.tolist(), minimum_ms=_gif_min_frame_ms) + [_gif_min_frame_ms]


def physical_gif_frame_indices(times, speedup):
    """Keep endpoints and select snapshots whose delays round to at least 20 ms."""
    physical_gif_durations_ms(times, speedup)  # Validate timestamps and speedup.
    times = np.asarray(times, dtype=float)
    # Keep near-20 ms snapshots rather than discarding every other frame.
    minimum_interval = speedup * (_gif_min_frame_ms - _gif_time_quantum_ms / 2) / 1000
    indices = [0]
    for index in range(1, len(times)-1):
        if times[index]-times[indices[-1]] >= minimum_interval:
            indices.append(index)
    if len(indices) > 1 and times[-1]-times[indices[-1]] < minimum_interval:
        indices[-1] = len(times)-1
    else:
        indices.append(len(times)-1)
    return indices


def _round_half_up(value: float) -> int:
    return int(np.floor(float(value) + 0.5))


def _quantize_gif_duration_ms(duration_ms: float, *, minimum_ms: int = _gif_time_quantum_ms) -> int:
    minimum_ms = max(int(minimum_ms), _gif_time_quantum_ms)
    units = max(_round_half_up(float(duration_ms) / _gif_time_quantum_ms), minimum_ms // _gif_time_quantum_ms)
    return int(units * _gif_time_quantum_ms)


def _quantize_gif_intervals_ms(intervals_s: list[float], *, minimum_ms: int = _gif_time_quantum_ms) -> list[int]:
    minimum_ms = max(int(minimum_ms), _gif_time_quantum_ms)
    minimum_cs = max(minimum_ms // _gif_time_quantum_ms, 1)
    durations = []
    exact_total_cs = 0.0
    quantized_total_cs = 0
    for interval_s in intervals_s:
        exact_total_cs += max(float(interval_s), 0.0) * 100.0
        next_total_cs = max(_round_half_up(exact_total_cs), quantized_total_cs + minimum_cs)
        durations.append((next_total_cs - quantized_total_cs) * _gif_time_quantum_ms)
        quantized_total_cs = next_total_cs
    return durations


def _infer_timestep_unit(timesteps: list[int]) -> int | None:
    positive_deltas = [int(b) - int(a) for a, b in zip(timesteps[:-1], timesteps[1:]) if int(b) > int(a)]
    if not positive_deltas:
        return None
    return max(min(positive_deltas), 1)


def _build_gif_durations_ms(
    timesteps: list[int],
    *,
    frame_interval_s: float | None,
    default_frame_duration_ms: int,
    min_frame_ms: int,
) -> list[int]:
    n_frames = len(timesteps)
    if n_frames <= 0:
        return []
    if n_frames == 1:
        return [_gif_time_quantum_ms]

    if frame_interval_s is None or float(frame_interval_s) <= 0.0:
        per_frame_ms = _quantize_gif_duration_ms(
            max(int(default_frame_duration_ms), int(min_frame_ms)),
            minimum_ms=min_frame_ms,
        )
        return [per_frame_ms] * (n_frames - 1) + [_gif_time_quantum_ms]

    timestep_unit = _infer_timestep_unit(timesteps) or 1
    intervals_s = []
    for current_timestep, next_timestep in zip(timesteps[:-1], timesteps[1:]):
        delta = max(int(next_timestep) - int(current_timestep), timestep_unit)
        intervals_s.append(float(frame_interval_s) * (delta / timestep_unit))

    return _quantize_gif_intervals_ms(intervals_s) + [_gif_time_quantum_ms]


def _create_gif_worker(task) -> str:
    frame_paths, output_file, durations = task
    images = [Image.open(path).convert("P", palette=Image.ADAPTIVE) for path in frame_paths]
    images[0].save(output_file, save_all=True, append_images=images[1:], duration=durations, loop=0)
    for img in images:
        img.close()
    return str(output_file)
