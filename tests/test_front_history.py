"""Tests for Pareto-front snapshots during training."""

from __future__ import annotations

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from src.metrics.front_history import (
    FrontRecorder,
    front_recorder_from_config,
    load_front_history,
)
from src.objectives import PINNObjectives
from src.optimizers import create_optimizer
from src.optimizers.base import Budget
from src.problems.base import ProblemConfig, build_problem


def test_recorder_snapshots_at_eval_multiples_and_keeps_front(tmp_path):
    rec = FrontRecorder(every_evals=10)
    F = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.5, 3.0, 1.0]])  # row 1 is dominated
    X = np.arange(6, dtype=float).reshape(3, 2)
    for step, evals in enumerate([0, 4, 8, 12, 16, 20]):
        rec.record(step=step, evals=evals, F=F, params=X)
    assert [s[1] for s in rec.snapshots] == [0, 12, 20]
    rec.finalize(step=5, evals=20, F=F[:1], params=X[:1])  # replaces the snapshot at 20 evals
    rec.save(tmp_path / "h.npz")

    snaps = load_front_history(tmp_path / "h.npz")
    assert [s["evals"] for s in snaps] == [0, 12, 20]
    np.testing.assert_array_equal(snaps[0]["F"], F[[0, 2]])
    np.testing.assert_array_equal(snaps[0]["params"], X[[0, 2]])
    np.testing.assert_array_equal(snaps[-1]["F"], F[:1])


def test_config_sets_interval_and_weights():
    rec = front_recorder_from_config({"front_snapshots": {"every_evals": 500, "weights": False}}, 64000)
    assert (rec.every_evals, rec.save_weights) == (500, False)
    assert front_recorder_from_config({}, 64000).every_evals == 6400  # default: 10 snapshots


def test_moo_bp_run_records_snapshots_by_evaluations(tmp_path):
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=1, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        jax.random.PRNGKey(1),
    )
    fit = PINNObjectives.from_problem(problem)
    x0 = np.asarray(fit.initial_vector())
    budget = Budget(max_steps=10, population_size=4, max_evals=40)
    budget.front_recorder = FrontRecorder(every_evals=16)
    create_optimizer("adam", mode="moo", seed=1).minimize(fit, x0, budget)

    # 4 evaluations per step: snapshots at 0, 16 and 32 evaluations (steps 0, 4, 8).
    snaps = budget.front_recorder.snapshots
    assert [(s[0], s[1]) for s in snaps] == [(0, 0), (4, 16), (8, 32)]
    for _, _, F, X in snaps:
        assert F.shape[1] == 3 and X.shape == (len(F), x0.size)


def test_final_front_keeps_weights_when_weights_are_off(tmp_path):
    from src.metrics.front_history import HISTORY_FILE, load_final_front

    rec = FrontRecorder(every_evals=1, save_weights=False)
    F = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    rec.record(step=0, evals=0, F=F, params=X)
    rec.finalize(step=1, evals=1, F=F[:1], params=X[:1])
    rec.save(tmp_path / HISTORY_FILE)

    snaps = load_front_history(tmp_path / HISTORY_FILE)
    assert snaps[0]["params"] is None
    final_F, final_params = load_final_front(tmp_path)
    np.testing.assert_array_equal(final_F, F[:1])
    np.testing.assert_array_equal(final_params, X[:1])


def test_load_final_front_reads_old_result_folders(tmp_path):
    from src.metrics.front_history import load_final_front

    assert load_final_front(tmp_path) is None
    np.save(tmp_path / "pareto_F.npy", np.ones((2, 3)))
    F, X = load_final_front(tmp_path)
    assert F.shape == (2, 3) and X is None
