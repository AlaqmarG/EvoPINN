"""Objective shape tests for vector and scalar modes."""

from __future__ import annotations

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from src.objectives import PINNObjectives
from src.problems.base import ProblemConfig, build_problem


def _tiny_problem(name: str):
    key = jax.random.PRNGKey(1)
    return build_problem(
        name,
        ProblemConfig(seed=1, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        key,
    )


def test_vector_mode_burgers():
    problem = _tiny_problem("burgers1d")
    fit = PINNObjectives.from_problem(problem)
    theta = fit.initial_vector()
    vec = fit(theta)
    assert vec.shape == (3,)
    assert jnp.all(jnp.isfinite(vec))


def test_scalar_mode_with_weights():
    problem = _tiny_problem("allen_cahn1d")
    fit = PINNObjectives.from_problem(problem)
    theta = fit.initial_vector()
    weights = jnp.array([1.0, 2.0, 0.5])
    scalar = fit(theta, weights=weights)
    vec = fit(theta)
    assert scalar.shape == ()
    assert jnp.allclose(scalar, jnp.dot(weights, vec))


def test_bound_scalar_mode():
    problem = _tiny_problem("burgers1d")
    fit = PINNObjectives.from_problem(problem).with_weights(jnp.ones(3))
    theta = fit.initial_vector()
    val = fit(theta)
    assert val.shape == ()
    assert jnp.isfinite(val)
