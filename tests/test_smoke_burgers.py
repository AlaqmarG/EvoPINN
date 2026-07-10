"""Smoke tests: tiny Burgers training with Adam and CMA-ES."""

from __future__ import annotations

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from evopinn.fitness import PINNFitness
from evopinn.optimizers.base import Budget
from evopinn.optimizers.soo.ea.cmaes import CMAESOptimizer
from evopinn.optimizers.soo.gd.adam import AdamOptimizer
from evopinn.problems.base import ProblemConfig, build_problem


def test_smoke_adam_burgers():
    key = jax.random.PRNGKey(2)
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=2, width=8, depth=2, n_domain=64, n_boundary=32, n_initial=32),
        key,
    )
    fit = PINNFitness.from_problem(problem).with_weights(jnp.ones(3))
    opt = AdamOptimizer(learning_rate=1e-2, verbose=False)
    key, subkey = jax.random.split(key)
    result = opt.minimize_problem(problem, Budget(n_steps=5), subkey)
    assert result.n_evals == 5
    assert result.best_theta.size == fit.vector_dim()
    assert len(result.history["total_loss"]) == 5


def test_smoke_cmaes_burgers():
    key = jax.random.PRNGKey(3)
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=3, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        key,
    )
    fit = PINNFitness.from_problem(problem).with_weights(jnp.ones(3))
    x0 = fit.initial_vector()
    opt = CMAESOptimizer(seed=3)
    result = opt.minimize(
        fit,
        x0,
        Budget(max_steps=2, population_size=8, max_evals=16),
    )
    assert result.n_evals >= 8
    assert result.best_theta.shape == x0.shape
