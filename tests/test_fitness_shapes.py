"""Fitness shape tests for vector and scalar modes."""

from __future__ import annotations

import numpy as np

from evopinn.fitness import PINNFitness
from evopinn.problems.base import ProblemConfig, build_problem


def _tiny_problem(name: str):
    return build_problem(
        name,
        ProblemConfig(seed=1, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        seed=1,
    )


def test_vector_mode_burgers():
    problem = _tiny_problem("burgers1d")
    fit = PINNFitness.from_problem(problem)
    theta = fit.initial_vector()
    vec = fit(theta)
    assert vec.shape == (3,)
    assert np.all(np.isfinite(vec))


def test_scalar_mode_with_weights():
    problem = _tiny_problem("allen_cahn1d")
    fit = PINNFitness.from_problem(problem)
    theta = fit.initial_vector()
    weights = np.array([1.0, 2.0, 0.5])
    scalar = fit(theta, weights=weights)
    vec = fit(theta)
    assert scalar.shape == ()
    assert np.allclose(scalar, np.dot(weights, vec))


def test_bound_scalar_mode():
    problem = _tiny_problem("burgers1d")
    fit = PINNFitness.from_problem(problem).with_weights(np.ones(3))
    theta = fit.initial_vector()
    val = fit(theta)
    assert val.shape == ()
    assert np.isfinite(val)
