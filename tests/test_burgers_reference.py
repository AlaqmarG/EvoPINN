"""The Burgers reference solution must solve the Burgers problem."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from src.problems.base import ProblemConfig, build_problem

NU = 0.01 / jnp.pi


@pytest.fixture(scope="module")
def u_ref():
    ref = build_problem("burgers1d", ProblemConfig(width=8, depth=2)).u_ref
    assert ref is not None
    return lambda t, x: ref(jnp.array([t, x])).reshape(())


def test_reference_satisfies_pde(u_ref):
    u_t = jax.grad(u_ref, argnums=0)
    u_x = jax.grad(u_ref, argnums=1)
    u_xx = jax.grad(u_x, argnums=1)
    for t in (0.1, 0.3, 0.6, 1.0):
        for x in (-0.7, -0.3, 0.02, 0.5):
            residual = u_t(t, x) + u_ref(t, x) * u_x(t, x) - NU * u_xx(t, x)
            assert abs(float(residual)) < 1e-6


def test_reference_initial_and_boundary_values(u_ref):
    for x in (-0.9, -0.25, 0.0, 0.6):
        assert float(u_ref(0.0, x)) == pytest.approx(float(-jnp.sin(jnp.pi * x)), abs=1e-9)
    for t in (0.2, 0.5, 1.0):
        assert float(u_ref(t, -1.0)) == pytest.approx(0.0, abs=1e-9)
        assert float(u_ref(t, 1.0)) == pytest.approx(0.0, abs=1e-9)


def test_zero_viscosity_has_no_reference():
    """Cole-Hopf needs nu > 0. Scoring nu = 0 used to crash after the whole run."""
    with pytest.warns(UserWarning, match="inviscid_burgers1d"):
        problem = build_problem("burgers1d", ProblemConfig(width=8, depth=2, extra={"nu": 0.0}))
    assert problem.u_ref is None


def test_inviscid_problem_keeps_its_reference_without_warning():
    from src.problems.inviscid_burgers1d import inviscid_burgers_exact

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem = build_problem("inviscid_burgers1d", ProblemConfig(width=8, depth=2))
    assert problem.u_ref is inviscid_burgers_exact
    assert not [w for w in caught if "no reference solution" in str(w.message)]
