"""Smoke test for parallel weighted-sum MOO/GD training."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from evopinn.fitness import PINNFitness
from evopinn.optimizers import create_optimizer
from evopinn.optimizers.base import Budget
from evopinn.problems.base import ProblemConfig, build_problem
from evopinn.train.runner import _plot_objective_space_artifacts


def test_smoke_moo_gd_adam_burgers():
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=5, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        seed=5,
    )
    fit = PINNFitness.from_problem(problem)
    x0 = np.asarray(fit.initial_vector())
    opt = create_optimizer("adam", mode="moo", seed=5, learning_rate=1e-2)
    result = opt.minimize(
        fit,
        x0,
        Budget(max_steps=2, population_size=4, max_evals=8),
    )
    assert result.mode == "moo"
    assert "pareto_F" in result.extras
    assert "pareto_X" in result.extras
    assert "objective_trajectory" in result.extras
    assert "objective_trajectory_steps" in result.extras
    F = np.asarray(result.extras["pareto_F"])
    assert F.ndim == 2 and F.shape[1] == 3
    assert result.n_evals == 8
    assert len(result.history["total_loss"]) == 2
    assert len(result.extras["objective_trajectory"]) == 2


def test_moo_gd_writes_pareto_and_trajectory_figures(tmp_path: Path) -> None:
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=6, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        seed=6,
    )
    fit = PINNFitness.from_problem(problem)
    x0 = np.asarray(fit.initial_vector())
    opt = create_optimizer("adam", mode="moo", seed=6, learning_rate=1e-2)
    result = opt.minimize(
        fit,
        x0,
        Budget(max_steps=2, population_size=4, max_evals=8),
    )
    _plot_objective_space_artifacts(
        run_dir=tmp_path,
        problem_name="burgers1d",
        opt_name="adam",
        result=result,
        highlight_idx=0,
    )
    pareto = tmp_path / "pareto.png"
    traj = tmp_path / "pareto_trajectory.png"
    assert pareto.exists() and pareto.stat().st_size > 0
    assert traj.exists() and traj.stat().st_size > 0
