"""Network options of a problem: ``weight_init`` and ``scale_inputs``."""

from __future__ import annotations

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
import numpy as np
import pytest
import yaml

jax.config.update("jax_enable_x64", True)

from src.metrics.nadir import load_nadir, nadir_entry_key
from src.networks.mlp import create_pinn_mlp
from src.networks.params import flatten_params
from src.problems.base import ProblemConfig, build_problem

RAISSI_CONFIG = "configs/burgers1d/moo/bp_free/nsga2/nsga2_seed0.yaml"


def _linears(params) -> list[eqx.nn.Linear]:
    leaves = jax.tree_util.tree_leaves(params, is_leaf=lambda m: isinstance(m, eqx.nn.Linear))
    return [m for m in leaves if isinstance(m, eqx.nn.Linear)]


def test_xavier_draws_cut_normal_weights_and_zero_biases():
    key = jax.random.PRNGKey(0)
    _, plain = create_pinn_mlp(key, width=40, depth=4)
    _, xavier = create_pinn_mlp(key, width=40, depth=4, weight_init="xavier")
    assert flatten_params(plain)[0].shape == flatten_params(xavier)[0].shape
    for m in _linears(xavier):
        std = np.sqrt(2.0 / sum(m.weight.shape))
        w = np.asarray(m.weight)
        assert np.all(np.asarray(m.bias) == 0)
        assert np.abs(w).max() <= 2 * std
        if w.size >= 1600:  # hidden 40 x 40: a cut normal keeps 88% of the deviation
            assert 0.8 * std < w.std() < 0.95 * std


def test_unknown_weight_init_is_refused():
    with pytest.raises(ValueError, match="weight_init"):
        create_pinn_mlp(jax.random.PRNGKey(0), weight_init="he")


def test_scaled_inputs_are_mapped_to_minus_one_one():
    key = jax.random.PRNGKey(0)
    lo, hi = (0.0, -1.0), (2.0, 3.0)
    scaled, nn_params = create_pinn_mlp(key, width=8, depth=2, input_box=(lo, hi))
    plain, _ = create_pinn_mlp(key, width=8, depth=2)
    params = jinns.parameters.Params(nn_params=nn_params, eq_params=None)
    z = jnp.array([[0.0, -1.0], [1.0, 1.0], [2.0, 3.0], [0.5, 0.0]])
    unit = 2 * (z - jnp.asarray(lo)) / (jnp.asarray(hi) - jnp.asarray(lo)) - 1
    for a, b in zip(z, unit):
        np.testing.assert_allclose(scaled(a, params), plain(b, params))


def test_burgers_with_raissis_network():
    cfg = ProblemConfig(width=20, depth=8, weight_init="xavier", scale_inputs=True,
                        n_domain=64, n_boundary=8, n_initial=8)
    bundle = build_problem("burgers1d", cfg, jax.random.PRNGKey(0))
    assert flatten_params(bundle.params.nn_params)[0].size == 3021
    with pytest.raises(ValueError, match="whole space"):
        build_problem("hjb2d", ProblemConfig(scale_inputs=True), jax.random.PRNGKey(0))


def test_nadir_is_stored_for_each_network():
    assert nadir_entry_key("burgers1d", 20, 3) == "burgers1d/width20_depth3"
    assert nadir_entry_key("burgers1d", 20, 8, "xavier", True, "float32") == (
        "burgers1d/width20_depth8_xavier_scaled_float32"
    )
    nadir = load_nadir("burgers1d", 20, 8, weight_init="xavier", scale_inputs=True,
                       dtype="float32", labels=["PDE", "IC", "BC"])
    assert nadir.shape == (3,) and np.all(nadir > 0)


def test_float32_runs_train_in_float32_and_score_in_float64():
    from src.objectives import PINNObjectives
    from src.problems.base import precision

    cfg = ProblemConfig(width=8, depth=2, dtype="float32", n_domain=64, n_boundary=8, n_initial=8)
    with precision("float32"):
        bundle = build_problem("burgers1d", cfg, jax.random.PRNGKey(0))
        fit = PINNObjectives.from_problem(bundle)
        x0 = jnp.asarray(fit.initial_vector())
        assert x0.dtype == bundle.interior_points.dtype == fit.loss_vector(x0).dtype == jnp.float32
        float32 = bundle.solution_metrics(bundle.params)["relative_l2"]
    assert jnp.ones(1).dtype == jnp.float64  # the run's precision ends with it
    float64 = bundle.solution_metrics(bundle.params)["relative_l2"]
    # The same float32 weights against the float64 reference: only the network's float32
    # rounding differs.
    assert float32 == pytest.approx(float64, rel=1e-5)
    with pytest.raises(ValueError, match="dtype"):
        precision("float16")


def test_lbfgs_takes_its_line_search_trials():
    from src.optimizers import create_optimizer

    opt = create_optimizer("lbfgs", history_size=50, linesearch_steps=50)
    assert (opt.history_size, opt.linesearch_steps) == (50, 50)


def test_runner_trains_raissis_burgers(tmp_path):
    from src.train.runner import run_experiment

    with open(RAISSI_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["budget"].update(max_steps=2, population_size=8)
    cfg["wandb"]["enabled"] = False
    cfg.update(result_subdir="run", run_name="run")
    run_experiment(cfg, output_dir=tmp_path, wandb_mode="disabled")
    saved = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert saved["n_params"] == 3021 and np.isfinite(saved["relative_l2"])
