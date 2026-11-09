"""Evaluate the physical wind schedule stored with native VF inlet files."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class inlet_schedule:
    target: float
    initial: float
    start: float
    duration: float
    ramp: bool
    roughness: float | None = None
    friction_velocity: float | None = None
    linear_gradient: float | None = None
    reference_height: float | None = None
    profile_heights: tuple | None = None
    profile_speeds: tuple | None = None

    def speed(self, time):
        """Read the recorded smoothstep ramp in physical seconds and m/s."""
        time = np.asarray(time, dtype=float)
        if not self.ramp:
            return np.full_like(time, self.target)
        if not np.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("A recorded wind ramp needs a positive finite duration")
        fraction = np.clip((time - self.start) / self.duration, 0, 1)
        return self.initial + (self.target - self.initial) * fraction**2 * (3 - 2*fraction)
