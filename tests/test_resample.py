"""New interior points every generation (``problem.resample_domain``) for distribution ES."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

jax.config.update("jax_enable_x64", True)

from src.objectives import PINNObjectives, population_fitness
from src.optimizers.base import Budget
from src.optimizers.bp_free.soo.de import DEOptimizer
from src.optimizers.bp_free.soo.openes import OpenESOptimizer
from src.problems import PROBLEM_REGISTRY
from src.problems.base import ProblemConfig, build_problem

SMOKE_CONFIG = "configs/smoke/burgers1d/soo/bp/adam/adam_seed2.yaml"


def _fitness(name: str = "burgers1d", resample: bool = True) -> PINNObjectives:
    cfg = ProblemConfig(
        width=8, depth=2, n_domain=64, n_boundary=32, n_initial=32, resample_domain=resample
    )
    fit = PINNObjectives.from_problem(build_problem(name, cfg, jax.random.PRNGKey(0)))
    return fit.with_weights(jnp.ones(fit.n_objectives()))


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_new_points_replace_only_the_interior_ones(name):
    fit = _fitness(name)
    old = fit.batch
    new = fit.with_new_domain(jax.random.PRNGKey(5))
    assert new.domain_batch.shape == old.domain_batch.shape
    assert new.domain_batch.dtype == old.domain_batch.dtype
    assert not np.allclose(new.domain_batch, old.domain_batch)
    for field in ("border_batch", "initial_batch"):
        a, b = getattr(old, field, None), getattr(new, field, None)
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    if fit.problem.sample_points is None:
        # Drawn in the same box as the training points.
        lo, hi = old.domain_batch.min(0), old.domain_batch.max(0)
        span = hi - lo
        assert np.all(new.domain_batch.min(0) >= lo - 0.1 * span)
        assert np.all(new.domain_batch.max(0) <= hi + 0.1 * span)


def test_losses_follow_the_batch_given_after_compiling():
    fit = _fitness()
    theta = jnp.asarray(fit.initial_vector())[None]
    on_fixed = population_fitness(fit, theta)
    fixed = fit.batch
    fit.batch = fit.with_new_domain(jax.random.PRNGKey(1))
    on_new = population_fitness(fit, theta)
    assert not np.allclose(on_fixed, on_new)
    np.testing.assert_allclose(on_new, np.asarray(fit(theta[0])).reshape(1))
    fit.batch = fixed
    np.testing.assert_allclose(population_fitness(fit, theta), on_fixed)


def test_openes_returns_its_mean_scored_on_the_fixed_points():
    fit = _fitness()
    fixed = fit.batch
    x0 = np.asarray(fit.initial_vector())
    result = OpenESOptimizer(seed=0).minimize(
        fit, x0, Budget(max_steps=3, population_size=8)
    )
    assert result.extras["resample_domain"] is True
    assert fit.batch is fixed
    expected = float(population_fitness(fit, jnp.asarray(result.best_theta)[None])[0])
    assert result.best_fitness == pytest.approx(expected)
    assert len(result.history["total_loss"]) == 3


def test_openes_without_resampling_is_unchanged():
    x0 = None
    results = []
    for resample in (False, False):
        fit = _fitness(resample=resample)
        x0 = np.asarray(fit.initial_vector()) if x0 is None else x0
        results.append(
            OpenESOptimizer(seed=0).minimize(fit, x0, Budget(max_steps=3, population_size=8))
        )
    assert results[0].extras["resample_domain"] is False
    np.testing.assert_array_equal(results[0].best_theta, results[1].best_theta)


def test_population_methods_refuse_new_points():
    fit = _fitness()
    with pytest.raises(ValueError, match="new interior points"):
        DEOptimizer(seed=0).minimize(
            fit, np.asarray(fit.initial_vector()), Budget(max_steps=2, population_size=8)
        )


def _config(method: str) -> dict:
    with open(SMOKE_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["problem"].update(name="burgers1d", width=20, depth=3, resample_domain=True)
    cfg["optimizer"] = {"name": method, "kwargs": {}}
    cfg["budget"].update(max_steps=2, population_size=8)
    cfg.update(mode="soo", paradigm="bp_free", result_subdir="run", run_name="run")
    return cfg


def test_runner_trains_openes_on_new_points(tmp_path):
    from src.train.runner import run_experiment

    run_experiment(_config("openes"), output_dir=tmp_path, wandb_mode="disabled")
    saved = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert np.isfinite(saved["best_fitness"])
    assert saved["best_fitness"] == pytest.approx(saved["residuals"]["total"])


@pytest.mark.parametrize("method", ["adam", "de", "nsga2"])
def test_runner_refuses_new_points_for_other_methods(tmp_path, method):
    from src.train.runner import run_experiment

    with pytest.raises(ValueError, match="resample_domain"):
        run_experiment(_config(method), output_dir=tmp_path, wandb_mode="disabled")
