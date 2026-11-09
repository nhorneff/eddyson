"""Physical flow quantities: velocity magnitude, resolved TKE, vorticity and Q."""
import numpy as np


def _array(values):
    return np.array(values, dtype=float, copy=True)


def compute_velocity_magnitude(vx, vy, vz):
    vx = _array(vx)
    vy = _array(vy)
    vz = _array(vz)
    return np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)


def compute_turbulent_kinetic_energy(vx_var, vy_var, vz_var):
    vx_var = _array(vx_var)
    vy_var = _array(vy_var)
    vz_var = _array(vz_var)
    return 0.5 * (vx_var + vy_var + vz_var)


def tke_from_samples(velocity, times=None):
    """Resolved TKE from velocity samples shaped (time, ..., 3), in m²/s².

    Without times every snapshot has equal weight. Physical times use
    trapezoidal averaging. Missing spatial samples remain NaN.
    """
    from .statistics import time_weights

    velocity = np.asarray(velocity, dtype=float)
    if velocity.ndim < 2 or len(velocity) < 2 or velocity.shape[-1] != 3:
        raise ValueError("Need at least two snapshots with three velocity components")
    weights = None if times is None else time_weights(times)
    if weights is not None and len(weights) != len(velocity):
        raise ValueError("Provide one time for every velocity snapshot")
    mean = np.average(velocity, axis=0, weights=weights)
    variance = np.average((velocity - mean)**2, axis=0, weights=weights)
    return .5 * variance.sum(axis=-1)


def compute_normal_vorticity(
    plane_kind: str,
    coord_a,
    coord_b,
    vx=None,
    vy=None,
    vz=None,
    *,
    vx_center=None,
    vy_center=None,
    vz_center=None,
):
    """Compute normal curl on a plane with at least two samples per axis.

    A singleton axis cannot supply its derivative; it must not be treated as
    a zero gradient, since that would imply an unmeasured flow assumption.
    """
    vx = vx_center if vx is None else vx
    vy = vy_center if vy is None else vy
    vz = vz_center if vz is None else vz

    coord_a = _array(coord_a)
    coord_b = _array(coord_b)
    if coord_a.ndim != 1 or coord_b.ndim != 1 or min(coord_a.size, coord_b.size) < 2:
        raise ValueError(
            "Normal vorticity requires at least two coordinates per in-plane "
            f"axis; got {coord_a.size} x {coord_b.size} for {plane_kind}."
        )
    vx = _array(vx)
    vy = _array(vy)
    vz = _array(vz)

    if plane_kind == "xplane":
        return np.gradient(vz, coord_a, axis=0) - np.gradient(vy, coord_b, axis=1)
    if plane_kind == "yplane":
        return np.gradient(vx, coord_b, axis=1) - np.gradient(vz, coord_a, axis=0)
    if plane_kind == "zplane":
        return np.gradient(vy, coord_a, axis=0) - np.gradient(vx, coord_b, axis=1)
    raise ValueError(f"Unsupported plane_kind '{plane_kind}'.")


def qcriterion_from_velocity_gradient(gradient) -> np.ndarray:
    """Compute Q = 0.5 * (||Omega||^2 - ||S||^2) from a 3x3 velocity gradient."""
    gradient = np.asarray(gradient, dtype=float)
    if gradient.shape[-1] != 9:
        raise ValueError("Expected a flattened 3x3 velocity-gradient array with 9 components.")

    grad = gradient.reshape((-1, 3, 3))
    strain = 0.5 * (grad + np.swapaxes(grad, 1, 2))
    rotation = 0.5 * (grad - np.swapaxes(grad, 1, 2))
    return 0.5 * (
        np.sum(rotation * rotation, axis=(1, 2))
        - np.sum(strain * strain, axis=(1, 2))
    )


def compute_qcriterion_field(field, *, velocity_name="velocity", qcriterion_name="qcriterion",
                             velocity_magnitude_name="velocity_magnitude", progress_bar=False):
    """Evaluate native-mesh velocity derivatives and attach physical Q and speed."""
    result = field.compute_derivative(
        scalars=velocity_name, gradient="velocity_gradient", qcriterion=False,
        preference="point", progress_bar=progress_bar)
    result.point_data[qcriterion_name] = qcriterion_from_velocity_gradient(result['velocity_gradient'])
    velocity = np.asarray(result.point_data[velocity_name], dtype=float)
    result.point_data[velocity_magnitude_name] = compute_velocity_magnitude(*velocity.T)
    return result


def compute_q(centers, velocity):
    """Q = -tr(grad(u)^2)/2 = (||Omega||²-||S||²)/2, in s^-2.

    Nonuniform, second-order differences at cell centres; stitching before
    differentiation ensures ordinary central differences at block interfaces.
    Outer domain boundaries use one-sided second-order differences.
    """
    q = np.zeros(velocity.shape[:3], dtype=np.float64)
    for i in range(3):
        derivative = np.gradient(velocity[..., i], centers[i], axis=i, edge_order=2)
        q -= 0.5 * derivative**2
        for j in range(i):
            a = np.gradient(velocity[..., i], centers[j], axis=j, edge_order=2)
            b = np.gradient(velocity[..., j], centers[i], axis=i, edge_order=2)
            q -= a*b
    return q
