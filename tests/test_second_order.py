"""NGD and ssBFGS bookkeeping: evaluation counts, returned weights and early stops."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from src.objectives import PINNObjectives
from src.optimizers import create_optimizer
from src.optimizers.base import Budget
from src.problems.base import ProblemConfig, build_problem


def train(name, steps, monkeypatch=None, method="ngd", **kwargs):
    """``(result, fitness, real loss evaluations)`` of one run from a fixed start."""
    problem = build_problem(name, ProblemConfig(width=20, depth=3), jax.random.PRNGKey(0))
    fitness = PINNObjectives.from_problem(problem)
    fitness = fitness.with_weights(jnp.ones(fitness.n_objectives()))
    calls = []
    cls = type(problem.loss)
    evaluate = cls.evaluate_per_sample

    def counted(self, *args, **kw):
        jax.debug.callback(lambda: calls.append(1))
        return evaluate(self, *args, **kw)

    if monkeypatch is not None:
        monkeypatch.setattr(cls, "evaluate_per_sample", counted)
    optimizer = create_optimizer(method, **kwargs)
    result = optimizer.minimize(
        fitness, np.asarray(fitness.initial_vector()), Budget(max_steps=steps)
    )
    jax.effects_barrier()
    return result, fitness, len(calls)


@pytest.mark.parametrize("name", ["burgers1d", "convection_diffusion1d"])
def test_counts_line_search_and_returns_the_best_weights(name, monkeypatch):
    result, fitness, calls = train(name, 5, monkeypatch)
    assert result.extras["steps"] == 5 and len(result.history["total_loss"]) == 5
    assert result.n_evals == calls > 5
    best = float(fitness(jnp.asarray(result.best_theta)))
    assert result.best_fitness == pytest.approx(best, rel=1e-9)
    seen = [*result.history["total_loss"], result.extras["final_fitness"]]
    assert result.best_fitness == pytest.approx(min(seen), rel=1e-6)


@pytest.mark.parametrize("name", ["burgers1d", "convection_diffusion1d"])
def test_ssbfgs_runs_and_returns_the_best_weights(name):
    result, fitness, _ = train(name, 20, method="ssbfgs")
    best = float(fitness(jnp.asarray(result.best_theta)))
    assert result.best_fitness == pytest.approx(best, rel=1e-9)
    assert result.best_fitness < 0.9 * result.history["total_loss"][0]
    assert result.n_evals > result.extras["steps"]


def test_early_stop_on_nan_is_not_a_perfect_score():
    result, fitness, _ = train("burgers1d", 20, learning_rate=float("nan"))
    start = float(fitness(fitness.initial_vector()))
    assert result.extras["steps"] == 1
    assert result.history["total_loss"] == pytest.approx([start])
    assert result.best_fitness == pytest.approx(start)
    assert result.n_evals < 20
