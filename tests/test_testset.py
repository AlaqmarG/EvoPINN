"""Test losses use fixed points that no training batch contains."""

# ruff: noqa: E402

from __future__ import annotations

import json
from typing import Any

import jax
import numpy as np
import pytest
import yaml

jax.config.update("jax_enable_x64", True)

from src.metrics.testset import (
    TEST_SEED,
    TestSetConfig,
    batch_for_test_set,
    losses_on_test_set,
    config_for_test_set,
)
from src.problems import PROBLEM_REGISTRY
from src.problems.base import ProblemConfig, build_problem

SMALL: dict[str, Any] = dict(width=8, depth=2, n_domain=64, n_boundary=32, n_initial=32)
SMOKE_CONFIG = "configs/smoke/burgers1d/soo/bp/adam/adam_seed2.yaml"
PROBLEMS = ["burgers1d", "allen_cahn1d", "helmholtz2d"]


def _rows(a) -> set[tuple[float, ...]]:
    return {tuple(float(v) for v in row) for row in np.asarray(a)}


def _train(name: str, seed: int):
    cfg = ProblemConfig(seed=seed, **SMALL)
    return build_problem(name, cfg, jax.random.PRNGKey(seed))


def _need(name: str) -> None:
    if name not in PROBLEM_REGISTRY:
        pytest.skip(f"{name} is not registered")


def test_key_for_test_set_differs_from_training_keys():
    for seed in range(1000):
        assert not np.array_equal(
            jax.random.PRNGKey(seed), jax.random.PRNGKey(TEST_SEED)
        )


def test_test_set_config_is_larger_and_uses_default_batches():
    train = ProblemConfig(seed=3, domain_batch_size=16, border_batch_size=8, **SMALL)
    cfg = config_for_test_set(train)
    assert cfg.n_domain > train.n_domain
    assert cfg.n_boundary > train.n_boundary and cfg.n_boundary % 4 == 0
    assert cfg.n_initial > train.n_initial
    assert cfg.domain_batch_size is None and cfg.border_batch_size is None
    assert cfg.initial_batch_size is None


@pytest.mark.parametrize("name", PROBLEMS)
def test_no_interior_point_is_shared_with_training(name):
    _need(name)
    problem = _train(name, seed=0)
    held = batch_for_test_set(name, problem.config)
    assert held.domain_batch.shape[0] > problem.config.n_domain

    train_points = _rows(problem.data.get_batch()[1].domain_batch)
    # Every later training batch too: the generator reshuffles but redraws nothing.
    data = problem.data
    for _ in range(3):
        data, batch = data.get_batch()
        train_points |= _rows(batch.domain_batch)
    assert train_points
    assert not (train_points & _rows(held.domain_batch))


@pytest.mark.parametrize("name", PROBLEMS)
def test_test_set_points_are_the_same_for_every_seed(name):
    _need(name)
    a = batch_for_test_set(name, _train(name, seed=0).config)
    b = batch_for_test_set(name, _train(name, seed=7).config)
    np.testing.assert_array_equal(
        np.asarray(a.domain_batch), np.asarray(b.domain_batch)
    )
    np.testing.assert_array_equal(
        np.asarray(a.border_batch), np.asarray(b.border_batch)
    )
    if hasattr(a, "initial_batch"):
        np.testing.assert_array_equal(
            np.asarray(a.initial_batch), np.asarray(b.initial_batch)
        )


def test_test_set_points_depend_on_the_test_set_seed_only():
    cfg = _train("burgers1d", seed=0).config
    a = batch_for_test_set("burgers1d", cfg)
    b = batch_for_test_set("burgers1d", cfg, TestSetConfig(seed=TEST_SEED + 1))
    assert not np.array_equal(np.asarray(a.domain_batch), np.asarray(b.domain_batch))


@pytest.mark.parametrize("name", PROBLEMS)
def test_losses_on_test_set_have_all_terms_and_do_not_touch_training_data(name):
    _need(name)
    touched, untouched = _train(name, seed=1), _train(name, seed=1)
    out = losses_on_test_set(touched, touched.params)
    # One loss per objective of the problem, and no other.
    shorts = [o.short for o in touched.objectives]
    assert {"pde", "ic", "bc", "tc"} & set(out) == set(shorts)
    assert all(np.isfinite(out[k]) and out[k] > 0.0 for k in shorts)
    assert out["n_domain"] > touched.config.n_domain
    # Weights are all 1, so the total is the sum of the terms.
    assert out["total"] == pytest.approx(sum(out[k] for k in shorts), rel=1e-9)
    # Training randomness: the next training batch is what it would have been.
    _, b1 = touched.data.get_batch()
    _, b2 = untouched.data.get_batch()
    np.testing.assert_array_equal(
        np.asarray(b1.domain_batch), np.asarray(b2.domain_batch)
    )


def test_test_set_loss_is_the_same_for_the_same_params_across_seeds():
    p0, p1 = _train("burgers1d", seed=0), _train("burgers1d", seed=1)
    # Same weights in both problems, so only the test points could differ.
    a = losses_on_test_set(p0, p0.params)
    b = losses_on_test_set(p1, p0.params)
    assert a["total"] == b["total"]


# Two training steps of each method on each problem, with the settings of ``configs/``.
NEW_PROBLEMS = ["convection1d", "reaction1d", "helmholtz2d", "convection_diffusion1d"]
RUNS = [("burgers1d", "adam", "soo", "bp")]
RUNS += [(name, "adam", "soo", "bp") for name in NEW_PROBLEMS]
RUNS += [
    ("convection_diffusion1d", "cmaes", "soo", "bp_free"),
    ("convection_diffusion1d", "ngd", "soo", "bp"),
    ("convection_diffusion1d", "adam_lbfgs", "soo", "bp"),
    ("convection_diffusion1d", "nsga3", "moo", "bp_free"),
    ("helmholtz2d", "adam", "moo", "bp"),
    ("hjb2d", "adam", "soo", "bp"),
    ("hjb2d", "adam_adversarial", "soo", "bp"),
    ("hjb2d", "nsga2", "moo", "bp_free"),
]


@pytest.mark.parametrize(("name", "method", "mode", "paradigm"), RUNS)
def test_run_saves_losses_on_test_set(tmp_path, name, method, mode, paradigm):
    from src.train.runner import run_experiment

    with open(SMOKE_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # The nadir of every registered problem is stored for this network size.
    cfg["problem"].update(name=name, width=20, depth=3)
    cfg["optimizer"] = {"name": method, "kwargs": {}}
    cfg["budget"].update(max_steps=2, population_size=8)
    cfg.update(mode=mode, paradigm=paradigm, result_subdir="run", run_name="run")
    run_experiment(cfg, output_dir=tmp_path, wandb_mode="disabled")

    saved = json.loads((tmp_path / "run" / "metrics.json").read_text())
    objectives = PROBLEM_REGISTRY[name].objectives
    assert saved["objectives"] == [o.key for o in objectives]
    assert np.isfinite(saved["relative_l2"])
    shorts = [o.short for o in objectives]
    assert {"pde", "ic", "bc", "tc"} & set(saved["test"]) == set(shorts)
    assert all(np.isfinite(saved["test"][k]) for k in (*shorts, "total"))
    assert saved["test"]["n_domain"] > cfg["problem"]["n_domain"]
    assert len(saved["selected_objectives"]) == len(objectives)
    assert set(saved["residuals"]) == {"total", *saved["objectives"]}
    history = np.load(tmp_path / "run" / "loss_history.npz")
    assert set(history.files) == {*saved["objectives"], "total_loss"}
    if name.startswith("hjb"):  # the paper's errors
        assert {"relative_l1", "relative_w11", "max_abs_error"} <= set(saved)
