"""Tests for Pareto-front snapshots during training."""

from __future__ import annotations

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from src.metrics.front_history import (
    HISTORY_FILE,
    FrontRecorder,
    front_recorder_from_config,
    load_front_history,
)
from src.objectives import PINNObjectives
from src.optimizers import create_optimizer
from src.optimizers.base import Budget
from src.problems.base import ProblemConfig, build_problem


def test_recorder_snapshots_at_step_multiples_and_keeps_front(tmp_path):
    rec = FrontRecorder(every_steps=3)
    F = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.5, 3.0, 1.0]])  # row 1 is dominated
    X = np.arange(6, dtype=float).reshape(3, 2)
    for step in range(7):
        rec.record(step=step, evals=10 * step, F=F, params=X)
    assert [s.step for s in rec.snapshots] == [0, 3, 6]
    rec.finalize(step=6, evals=60, F=F[:1], params=X[:1])  # replaces the snapshot at step 6
    rec.save(tmp_path / "h.npz")

    snaps = load_front_history(tmp_path / "h.npz")
    assert [(s["step"], s["evals"]) for s in snaps] == [(0, 0), (3, 30), (6, 60)]
    np.testing.assert_array_equal(snaps[0]["F"], F[[0, 2]])
    np.testing.assert_array_equal(snaps[0]["params"], X[[0, 2]])
    np.testing.assert_array_equal(snaps[-1]["F"], F[:1])
    assert not any(s["in_archive"].any() for s in snaps)  # no archive without archive_size


def test_config_sets_interval_and_weights():
    rec = front_recorder_from_config({"front_snapshots": {"every_steps": 500, "weights": False}}, 64000)
    assert (rec.every_steps, rec.save_weights) == (500, False)
    assert front_recorder_from_config({}, 64000).every_steps == 6400  # default: 10 snapshots


def test_recorder_marks_the_archive_and_final_front_returns_it(tmp_path):
    from src.metrics.front_history import load_final_front

    rng = np.random.default_rng(0)
    F = rng.dirichlet([1, 1, 1], size=60)  # non-dominated, inside the nadir box
    X = rng.normal(size=(60, 4))
    rec = FrontRecorder(every_steps=1, archive_size=9, nadir=np.ones(3))
    rec.record(step=0, evals=60, F=F, params=X)
    rec.finalize(step=1, evals=120, F=F, params=X)
    rec.save(tmp_path / HISTORY_FILE)

    snaps = load_front_history(tmp_path / HISTORY_FILE)
    assert all(s["in_archive"].sum() == 9 for s in snaps)
    archive, everything = load_final_front(tmp_path), load_final_front(tmp_path, archive=False)
    assert archive is not None and everything is not None
    arch_F, arch_X = archive
    assert arch_X is not None
    assert arch_F.shape == (9, 3) and arch_X.shape == (9, 4)
    all_F, _ = everything
    assert len(all_F) == len(snaps[-1]["F"]) > 9


def test_moo_bp_run_records_snapshots_by_step(tmp_path):
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=1, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        jax.random.PRNGKey(1),
    )
    fit = PINNObjectives.from_problem(problem)
    x0 = np.asarray(fit.initial_vector())
    budget = Budget(max_steps=10, population_size=4)
    budget.front_recorder = FrontRecorder(every_steps=4)
    result = create_optimizer("adam", mode="moo", seed=1).minimize(fit, x0, budget)

    # 4 networks: snapshots at steps 0, 4 and 8 (0, 16 and 32 evaluations).
    snaps = budget.front_recorder.snapshots
    assert [(s.step, s.evals) for s in snaps] == [(0, 0), (4, 16), (8, 32)]
    for s in snaps:
        assert s.F.shape[1] == 3 and s.params.shape == (len(s.F), x0.size)
    assert result.n_evals == 40 and result.extras["population_F"].shape == (4, 3)


def test_final_front_keeps_weights_when_weights_are_off(tmp_path):
    from src.metrics.front_history import load_final_front

    rec = FrontRecorder(every_steps=1, save_weights=False)
    F = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    rec.record(step=0, evals=0, F=F, params=X)
    rec.finalize(step=1, evals=1, F=F[:1], params=X[:1])
    rec.save(tmp_path / HISTORY_FILE)

    snaps = load_front_history(tmp_path / HISTORY_FILE)
    assert snaps[0]["params"] is None
    final = load_final_front(tmp_path)
    assert final is not None
    final_F, final_params = final
    np.testing.assert_array_equal(final_F, F[:1])
    np.testing.assert_array_equal(final_params, X[:1])


def test_load_final_front_reads_old_result_folders(tmp_path):
    from src.metrics.front_history import load_final_front

    assert load_final_front(tmp_path) is None
    np.save(tmp_path / "pareto_F.npy", np.ones((2, 3)))
    old = load_final_front(tmp_path)
    assert old is not None
    F, X = old
    assert F.shape == (2, 3) and X is None
