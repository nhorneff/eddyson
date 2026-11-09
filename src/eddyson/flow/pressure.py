"""Convert explicitly identified VirtualFluids density perturbations to Pa."""

import numpy as np


def pressure_from_density(density, velocity_ratio, *, density_ratio=1.0, reference=0.0):
    """Return gauge pressure from a density perturbation and VF unit ratios.

    Raw lattice density perturbations need the solver's density_ratio.
    Probe rho already includes that ratio, so use density_ratio=1 there.
    VF volume output named rho is already pressure-scaled in the native writer;
    do not apply this conversion to it. velocity_ratio is dx/dt in m/s.
    reference is an optional pressure offset in Pa.
    """
    for name, value in (("velocity_ratio", velocity_ratio), ("density_ratio", density_ratio)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not np.isfinite(reference):
        raise ValueError("reference must be finite")
    return np.asarray(density, dtype=float) * density_ratio * velocity_ratio**2 / 3 + reference
