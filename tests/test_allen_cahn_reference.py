"""The Allen-Cahn reference solution must solve the Allen-Cahn problem.

The stored file comes from Chebyshev collocation (N = 1024) with Radau in time.
These tests check it against a fresh solve with a different method (4th-order finite
differences with BDF). A second Chebyshev solve is left out because it takes minutes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from src.problems import _reference as ref
from src.problems.base import ProblemConfig, build_problem

EPS = 0.01


@pytest.fixture(scope="module")
def u_ref():
    problem = build_problem("allen_cahn1d", ProblemConfig(width=8, depth=2))
    return problem.u_ref


def scalar(u_ref):
    return lambda t, x: u_ref(jnp.array([t, x])).reshape(())


def evaluate(u_ref, t, x):
    """Reference on the tensor grid t x x, shape (len(t), len(x))."""
    tx = jnp.stack(jnp.meshgrid(jnp.asarray(t), jnp.asarray(x), indexing="ij"), axis=-1)
    return np.asarray(u_ref(tx))[..., 0]


def test_shapes(u_ref):
    assert u_ref(jnp.array([0.3, 0.2])).shape == (1,)
    assert u_ref(jnp.zeros((5, 2))).shape == (5, 1)
    assert u_ref(jnp.zeros((4, 3, 2))).shape == (4, 3, 1)


def test_initial_and_boundary_values(u_ref):
    x = np.linspace(-1.0, 1.0, 41)
    u0 = evaluate(u_ref, [0.0], x)[0]
    assert np.max(np.abs(u0 - x**2 * np.cos(np.pi * x))) < 1e-10
    t = np.linspace(0.0, 1.0, 37)
    for wall in (-1.0, 1.0):
        assert np.max(np.abs(evaluate(u_ref, t, [wall]) + 1.0)) < 1e-10


def test_stored_file_matches_finite_differences(u_ref):
    """Different method, off-snapshot times: agree to better than 1e-6 (about 7e-8 seen)."""
    t = np.sort(np.random.default_rng(0).uniform(0.0, 1.0, 12))
    _, x, fd = ref.solve_fd(8000, t)
    got = evaluate(u_ref, t, x[::4])
    assert np.max(np.abs(got - fd[:, ::4])) < 1e-6


def test_finite_difference_resolutions_agree():
    t = np.linspace(0.0, 1.0, 6)
    _, _, coarse = ref.solve_fd(4000, t)
    _, _, fine = ref.solve_fd(8000, t)
    assert np.max(np.abs(coarse - fine[:, ::2])) < 1e-6


def test_residual_away_from_interface(u_ref):
    """The PDE residual is small on the plateaus, where |u_x| is small."""
    f = scalar(u_ref)
    u_t = jax.grad(f, argnums=0)
    u_x = jax.grad(f, argnums=1)
    u_xx = jax.grad(u_x, argnums=1)

    @jax.jit
    @jax.vmap
    def residual(t, x):
        u = f(t, x)
        r = u_t(t, x) - EPS**2 * u_xx(t, x) + 5.0 * u**3 - 5.0 * u
        return r, u_x(t, x)

    t, x = jnp.meshgrid(jnp.array([0.1, 0.4, 0.7, 1.0]), jnp.linspace(-0.95, 0.95, 39))
    r, slope = residual(t.ravel(), x.ravel())
    plateau = np.abs(np.asarray(slope)) < 0.5
    assert plateau.sum() > 40
    assert np.max(np.abs(np.asarray(r)[plateau])) < 1e-5


def test_missing_file_is_created(u_ref, tmp_path):
    path = tmp_path / "data" / "reference.npz"
    made = ref.AllenCahnReference(EPS, 1.0, path)
    assert [p.name for p in path.parent.iterdir()] == ["reference.npz"]
    t, x = np.linspace(0.0, 1.0, 7), np.linspace(-1.0, 1.0, 21)
    np.testing.assert_allclose(evaluate(made, t, x), evaluate(u_ref, t, x), atol=1e-9)


@pytest.mark.parametrize("eps, tmax", [(0.02, 1.0), (EPS, 2.0)])
def test_other_parameters_have_no_reference(eps, tmax):
    """The stored file never scores another problem; training still works."""
    with pytest.raises(ValueError):
        ref.AllenCahnReference(eps, tmax)
    config = ProblemConfig(width=8, depth=2, tmax=tmax, extra={"eps": eps})
    with pytest.warns(UserWarning, match="no solution error"):
        assert build_problem("allen_cahn1d", config).u_ref is None
