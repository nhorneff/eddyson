import numpy as np
import pytest

from eddyson.flow.fields import compute_q, compute_turbulent_kinetic_energy, qcriterion_from_velocity_gradient
from eddyson.flow.pressure import pressure_from_density


def test_q_for_rotation_strain_and_nonuniform_mesh():
    gradient = np.array([[[0., -2, 0], [2, 0, 0], [0, 0, 0]],
                         [[2., 0, 0], [0, -2, 0], [0, 0, 0]]])
    np.testing.assert_allclose(qcriterion_from_velocity_gradient(gradient.reshape(-1, 9)), [4, -4])
    centers = [np.array([-2., -.4, 0., 1., 3.])] * 3
    x, y, z = np.meshgrid(*centers, indexing="ij")
    np.testing.assert_allclose(compute_q(centers, np.stack([-2*y, 2*x, z*0], axis=-1)), 4)


def test_resolved_tke_uses_component_variances():
    np.testing.assert_allclose(compute_turbulent_kinetic_energy([2, 4], [3, 5], [5, 7]), [5, 8])


def test_pressure_conversion_uses_explicit_density_and_velocity_scaling():
    np.testing.assert_allclose(pressure_from_density([.01, -.01], 30, density_ratio=1.2), [3.6, -3.6])
    np.testing.assert_allclose(pressure_from_density([.012], 30, reference=100), [103.6])
    with pytest.raises(ValueError):
        pressure_from_density([1], 0)
