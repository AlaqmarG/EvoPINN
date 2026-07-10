"""Smoke test for NSGA-II multi-objective PINN training."""

from __future__ import annotations

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from evopinn.fitness import PINNFitness
from evopinn.optimizers.base import Budget
from evopinn.optimizers.moo.ea.nsga2 import NSGA2Optimizer
from evopinn.problems.base import ProblemConfig, build_problem


def test_smoke_nsga2_burgers():
    key = jax.random.PRNGKey(4)
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=4, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        key,
    )
    fit = PINNFitness.from_problem(problem)
    x0 = np.asarray(fit.initial_vector())
    opt = NSGA2Optimizer(seed=4)
    result = opt.minimize(
        fit,
        x0,
        Budget(max_steps=2, population_size=8, max_evals=16),
    )
    assert result.mode == "moo"
    assert "pareto_F" in result.extras
    F = np.asarray(result.extras["pareto_F"])
    assert F.ndim == 2 and F.shape[1] == 3
    assert result.best_theta.shape == x0.shape
