"""Tests for the Adam -> L-BFGS optimizer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from src.metrics.front_history import FrontRecorder
from src.objectives import PINNObjectives
from src.optimizers.base import Budget
from src.optimizers.bp import AdamOptimizer
from src.optimizers.bp.adam_lbfgs import AdamLBFGSOptimizer
from src.problems.base import ProblemConfig, build_problem


class Rosenbrock:
    """Extended Rosenbrock as the first of three loss terms (the others are zero).

    ``calls`` counts every evaluation of ``loss_vector`` that actually runs.
    """

    def __init__(self, dim: int = 6):
        self.dim = dim
        self.calls = 0

    def _count(self) -> None:
        self.calls += 1

    def n_objectives(self) -> int:
        return 3

    def initial_vector(self) -> np.ndarray:
        return np.full(self.dim, -1.0)

    def loss_vector(self, x):
        jax.debug.callback(lambda: self._count())
        f = jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
        return jnp.stack([f, jnp.zeros(()), jnp.zeros(())])


def _total(fit: Rosenbrock, theta: np.ndarray) -> float:
    return float(np.asarray(fit.loss_vector(jnp.asarray(theta))).sum())


def test_beats_adam_alone():
    steps = 60
    fit = Rosenbrock()
    x0 = fit.initial_vector()
    adam = AdamOptimizer(learning_rate=1e-3).minimize(fit, x0, Budget(max_steps=steps))
    both = AdamLBFGSOptimizer().minimize(fit, x0, Budget(max_steps=steps))
    assert float(both.best_fitness) < 0.1 * float(adam.best_fitness)
    assert both.extras["returned"] == "lbfgs"
    assert both.extras["adam_steps"] == 30 and both.extras["lbfgs_steps"] == 30


def test_history_length_equals_steps():
    fit = Rosenbrock()
    res = AdamLBFGSOptimizer(adam_fraction=0.25).minimize(
        fit, fit.initial_vector(), Budget(max_steps=20)
    )
    assert res.extras["steps"] == 20
    assert res.extras["adam_steps"] == 5 and res.extras["lbfgs_steps"] == 15
    # Unnamed objectives of a plain vector function are recorded as f0, f1, ...
    for key in ("f0", "f1", "f2", "total_loss"):
        assert len(res.history[key]) == 20


def test_evaluation_counts_match_real_evaluations():
    fit = Rosenbrock()
    res = AdamLBFGSOptimizer().minimize(fit, fit.initial_vector(), Budget(max_steps=20))
    jax.effects_barrier()
    ex = res.extras
    assert ex["lbfgs_linesearch_evals"] >= 1
    assert len(ex["lbfgs_linesearch_trials_per_step"]) == ex["lbfgs_steps"]
    assert res.n_evals == ex["adam_evals"] + ex["lbfgs_evals"]
    assert ex["lbfgs_evals"] == ex["lbfgs_steps"] + ex["lbfgs_linesearch_evals"]
    # Real loss evaluations include one objective evaluation at the end of each phase.
    # run_weighted_gd vmaps the step, which turns the line search's lax.cond into a
    # select that runs both branches, so a trial can really cost two evaluations. The
    # algorithmic count (n_evals) is a lower bound and twice the trials an upper one.
    assert res.n_evals + 2 <= fit.calls
    assert fit.calls <= ex["adam_steps"] + ex["lbfgs_steps"] + 2 * ex["lbfgs_linesearch_evals"] + 2


@pytest.mark.parametrize("every", [1, 3])
def test_callback_steps_are_continuous(every):
    seen: list[int] = []
    fit = Rosenbrock()
    budget = Budget(max_steps=12, log_every=every, step_callback=lambda s, p: seen.append(s))
    AdamLBFGSOptimizer().minimize(fit, fit.initial_vector(), budget)
    assert seen == sorted(seen) and len(set(seen)) == len(seen)
    assert seen[0] == 1 and seen[-1] <= 12
    if every == 1:
        assert seen == list(range(1, 13))
    assert any(s > 6 for s in seen)  # the L-BFGS phase reports whole-run steps


def test_front_snapshots_use_whole_run_steps_and_evals():
    fit = Rosenbrock()
    rec = FrontRecorder(every_steps=2)
    res = AdamLBFGSOptimizer().minimize(
        fit, fit.initial_vector(), Budget(max_steps=10, front_recorder=rec)
    )
    steps = [s.step for s in rec.snapshots]
    evals = [s.evals for s in rec.snapshots]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    assert any(s >= 5 for s in steps)
    assert evals == sorted(evals) and evals[-1] <= res.n_evals
    assert evals[0] == 0


def test_returns_better_of_handoff_and_final():
    fit = Rosenbrock()
    res = AdamLBFGSOptimizer().minimize(fit, fit.initial_vector(), Budget(max_steps=30))
    assert np.isclose(float(res.best_fitness), _total(fit, res.best_theta))
    assert float(res.best_fitness) <= res.history["total_loss"][15]


def test_only_soo_and_valid_fraction():
    fit = Rosenbrock()
    with pytest.raises(ValueError):
        AdamLBFGSOptimizer(mode="moo").minimize(fit, fit.initial_vector(), Budget(max_steps=4))
    with pytest.raises(ValueError):
        AdamLBFGSOptimizer(adam_fraction=1.5).minimize(
            fit, fit.initial_vector(), Budget(max_steps=4)
        )


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_single_phase_fractions(fraction):
    fit = Rosenbrock()
    res = AdamLBFGSOptimizer(adam_fraction=fraction).minimize(
        fit, fit.initial_vector(), Budget(max_steps=6)
    )
    assert res.extras["steps"] == 6
    assert len(res.history["total_loss"]) == 6


def test_tiny_burgers_run():
    key = jax.random.PRNGKey(2)
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=2, width=8, depth=2, n_domain=64, n_boundary=32, n_initial=32),
        key,
    )
    fit = PINNObjectives.from_problem(problem).with_weights(jnp.ones(3))
    x0 = np.asarray(fit.initial_vector())
    opt = AdamLBFGSOptimizer(learning_rate=1e-2)
    result = opt.minimize(fit, x0, Budget(max_steps=8))
    assert result.best_theta.size == fit.vector_dim()
    assert len(result.history["total_loss"]) == 8
    assert np.isfinite(float(result.best_fitness))
    assert result.n_evals == result.extras["adam_evals"] + result.extras["lbfgs_evals"]
    assert float(result.best_fitness) <= result.history["total_loss"][0]


def test_logged_steps_do_not_shift_in_the_second_phase():
    """48 Adam steps are not a multiple of 10; L-BFGS still logs at 50, 60, ..."""
    seen: list[int] = []
    fit = Rosenbrock()
    budget = Budget(max_steps=97, log_every=10, step_callback=lambda s, p: seen.append(s))
    res = AdamLBFGSOptimizer().minimize(fit, fit.initial_vector(), budget)
    assert res.extras["adam_steps"] == 48
    assert seen == [1, *range(10, 91, 10)]


def test_no_host_callback_in_the_training_loop(monkeypatch):
    class Quadratic(Rosenbrock):
        def loss_vector(self, x):
            return jnp.stack([jnp.sum((x - 2.0) ** 2 + x**4), jnp.zeros(()), jnp.zeros(())])

    def forbidden(*args, **kwargs):
        raise AssertionError("host callback in the training loop")

    monkeypatch.setattr(jax.debug, "callback", forbidden)
    fit = Quadratic()
    res = AdamLBFGSOptimizer().minimize(fit, fit.initial_vector(), Budget(max_steps=10))
    trials = res.extras["lbfgs_linesearch_trials_per_step"]
    assert len(trials) == 5 and all(n >= 1 for n in trials)
