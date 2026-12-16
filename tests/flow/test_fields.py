import numpy as np
import pytest

from reference_repos.eddyson.src.eddyson.flow.fields import compute_q, compute_turbulent_kinetic_energy, qcriterion_from_velocity_gradient
from reference_repos.eddyson.src.eddyson.flow.pressure import pressure_from_density
from reference_repos.eddyson.src.eddyson.flow.fields import tke_from_samples, compute_normal_vorticity


def test_q_for_rotation_strain_and_nonuniform_mesh():
    gradient = np.array([[[0., -2, 0], [2, 0, 0], [0, 0, 0]],
                         [[2., 0, 0], [0, -2, 0], [0, 0, 0]]])
    np.testing.assert_allclose(qcriterion_from_velocity_gradient(gradient.reshape(-1, 9)), [4, -4])
    centers = [np.array([-2., -.4, 0., 1., 3.])] * 3
    x, y, z = np.meshgrid(*centers, indexing="ij")
    np.testing.assert_allclose(compute_q(centers, np.stack([-2*y, 2*x, z*0], axis=-1)), 4)


def test_resolved_tke_uses_component_variances():
    np.testing.assert_allclose(compute_turbulent_kinetic_energy([2, 4], [3, 5], [5, 7]), [5, 8])


def test_tke_from_velocity_snapshots_respects_irregular_physical_times():
    velocity = np.array([[0., 0, 0], [2, 0, 0], [4, 0, 0]])
    assert tke_from_samples(velocity) == pytest.approx(4 / 3)
    assert tke_from_samples(velocity, times=[0, 1, 3]) == pytest.approx(17 / 18)
    with pytest.raises(ValueError):
        tke_from_samples(velocity, times=[0, 1, 1])


def test_pressure_conversion_uses_explicit_density_and_velocity_scaling():
    np.testing.assert_allclose(pressure_from_density([.01, -.01], 30, density_ratio=1.2), [3.6, -3.6])
    np.testing.assert_allclose(pressure_from_density([.012], 30, reference=100), [103.6])
    with pytest.raises(ValueError):
        pressure_from_density([1], 0)


@pytest.mark.parametrize('plane_kind', ['xplane', 'yplane', 'zplane'])
def test_normal_vorticity_on_nonuniform_coordinates(plane_kind):
    a, b = np.array([-2., -.3, .2, 3.]), np.array([-1., 0., 2.])
    aa, bb = np.meshgrid(a, b, indexing='ij')
    # Solid-body rotation about each positive plane normal, with omega = 2.
    components = {
        'xplane': (np.zeros_like(aa), -bb, aa),
        'yplane': (bb, np.zeros_like(aa), -aa),
        'zplane': (-bb, aa, np.zeros_like(aa)),
    }
    np.testing.assert_allclose(compute_normal_vorticity(plane_kind, a, b, *components[plane_kind]), 2)
    with pytest.raises(ValueError, match='at least two'):
        compute_normal_vorticity(plane_kind, [0], b, *components[plane_kind])
