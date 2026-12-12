"""Smoke tests for the shared SOO/BP and MOO/BP weighted-sum loop (JAX)."""

from __future__ import annotations

from pathlib import Path

import jax
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
jax.config.update("jax_enable_x64", True)

from src.objectives import PINNObjectives
from src.optimizers import BP_REGISTRY, create_optimizer, is_moo
from src.optimizers.base import Budget
from src.optimizers.bp import AdamOptimizer
from src.optimizers.bp.weights import sample_scalar_weights
from src.optimizers.taxonomy import objective_type, taxonomy_label
from src.problems.base import ProblemConfig, build_problem
from src.train.runner import _plot_objective_space_artifacts
from src.utils.report.tables import dedupe_comparison_runs


def _small_fitness(seed: int) -> tuple[PINNObjectives, np.ndarray]:
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=seed, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        jax.random.PRNGKey(seed),
    )
    fit = PINNObjectives.from_problem(problem)
    return fit, np.asarray(fit.initial_vector())


@pytest.mark.parametrize("name", sorted(BP_REGISTRY))
def test_soo_bp_trains_one_network_on_unweighted_sum(name: str) -> None:
    fit, x0 = _small_fitness(4)
    kwargs = {"learning_rate": 1e-2} if name == "adam" else {}
    result = create_optimizer(name, mode="soo", **kwargs).minimize(fit, x0, Budget(n_steps=20))

    assert result.mode == "soo"
    assert result.n_evals == 20
    assert len(result.history["total_loss"]) == 20
    assert result.best_theta.shape == x0.shape
    F_end = np.asarray(fit.loss_vector(result.best_theta))
    np.testing.assert_allclose(float(result.best_fitness), F_end.sum(), rtol=1e-6)
    assert F_end.sum() < float(np.asarray(fit.loss_vector(x0)).sum())


@pytest.mark.parametrize("name", sorted(BP_REGISTRY))
def test_moo_bp_runs_and_returns_front(name: str) -> None:
    fit, x0 = _small_fitness(5)
    opt = create_optimizer(name, mode="moo", seed=5)
    result = opt.minimize(fit, x0, Budget(max_steps=3, population_size=6, max_evals=18))

    assert result.mode == "moo"
    assert result.n_evals == 18
    assert len(result.history["total_loss"]) == 3
    F = np.asarray(result.extras["pareto_F"])
    X = np.asarray(result.extras["pareto_params"])
    assert F.ndim == 2 and F.shape[1] == 3 and len(F) >= 1
    assert X.shape == (len(F), x0.size)
    assert np.all(np.isfinite(F))
    # The returned front matches the objectives of the returned parameters.
    np.testing.assert_allclose(np.asarray(fit.loss_vector(X[0])), F[0], rtol=1e-6)


def test_moo_bp_members_diverge_and_improve() -> None:
    fit, x0 = _small_fitness(7)
    opt = create_optimizer("adam", mode="moo", seed=7, learning_rate=1e-2)
    result = opt.minimize(fit, x0, Budget(max_steps=50, population_size=8, max_evals=400))
    F_pop = np.asarray(result.extras["population_F"])
    # Different scalarizations lead to different solutions from the same start.
    assert np.unique(np.round(F_pop, 12), axis=0).shape[0] > 1
    start_total = float(np.asarray(fit.loss_vector(x0)).sum())
    assert result.history["total_loss"][-1] < start_total


def test_moo_bp_writes_pareto_figures(tmp_path: Path) -> None:
    fit, x0 = _small_fitness(6)
    result = create_optimizer("adam", mode="moo", seed=6).minimize(
        fit, x0, Budget(max_steps=2, population_size=4, max_evals=8)
    )
    _plot_objective_space_artifacts(
        run_dir=tmp_path, problem_name="burgers1d", opt_name="adam", result=result, highlight_idx=0
    )
    assert (tmp_path / "pareto.png").stat().st_size > 0
    assert (tmp_path / "pareto_trajectory.png").stat().st_size > 0


def test_scalar_weights_sum_to_n_objectives_with_corners_first() -> None:
    w = sample_scalar_weights(10, 3, seed=0)
    assert w.shape == (10, 3)
    # Same scale as SOO's unweighted sum, whose weights (1, 1, 1) also sum to 3.
    np.testing.assert_allclose(w.sum(axis=1), 3.0)
    np.testing.assert_allclose(w[:3], 3.0 * np.eye(3))
    assert np.all(w >= 0)
    np.testing.assert_array_equal(w, sample_scalar_weights(10, 3, seed=0))


def test_mode_selects_soo_or_moo_variant() -> None:
    soo, moo = create_optimizer("adam"), create_optimizer("adam", mode="moo")
    assert isinstance(soo, AdamOptimizer) and isinstance(moo, AdamOptimizer)
    assert (soo.mode, moo.mode) == ("soo", "moo")
    assert not is_moo("adam") and is_moo("adam", mode="moo") and is_moo("nsga2")
    assert taxonomy_label("adam", mode="soo") == "SOO/BP"
    assert taxonomy_label("adam", mode="moo") == "MOO/BP"
    assert objective_type("nsga2") == "moo" and objective_type("cmaes", mode="moo") == "soo"


def test_dedupe_keeps_soo_and_moo_runs_of_same_optimizer() -> None:
    df = pd.DataFrame(
        {
            "problem": ["burgers1d"] * 3,
            "optimizer": ["adam", "adam", "adam"],
            "mode": ["soo", "moo", "moo"],
            "seed": [0, 0, 0],
            "run_dir": ["r/a", "r/b", "r/archive/b"],
        }
    )
    out = dedupe_comparison_runs(df)
    assert sorted(out["mode"]) == ["moo", "soo"]
    assert "r/b" in set(out["run_dir"])
