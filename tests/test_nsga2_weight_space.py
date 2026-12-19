"""NSGA-II with variation for network weights: nsga2_sa_gm_without_x and nsga2_sa_align."""

from __future__ import annotations

import json
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from pymoo.core.population import Population

jax.config.update("jax_enable_x64", True)

from src.objectives import PINNObjectives, population_objectives
from src.optimizers import MOO_REGISTRY, create_optimizer, is_moo
from src.optimizers.base import Budget
from src.optimizers.bp_free.moo.nsga2_sa_align import NSGA2SAAlignOptimizer
from src.optimizers.bp_free.moo.nsga2_sa_gm_without_x import NSGA2SAGMWithoutXOptimizer
from src.optimizers.bp_free.weight_space import (
    SIGMA_KEY,
    AlignedCrossover,
    CopyParent,
    SelfAdaptiveGaussianMutation,
    align_units,
    layer_scale,
    linear_layers,
    unit_index,
)
from src.optimizers.taxonomy import optimizer_display_name, paradigm, taxonomy_label
from src.problems.base import ProblemConfig, build_problem

NAMES = ("nsga2_sa_gm_without_x", "nsga2_sa_align")
SMOKE_CONFIG = "configs/smoke/burgers1d/soo/bp/adam/adam_seed2.yaml"


@pytest.fixture(scope="module")
def fit() -> PINNObjectives:
    cfg = ProblemConfig(width=8, depth=3, n_domain=64, n_boundary=32, n_initial=32)
    return PINNObjectives.from_problem(build_problem("burgers1d", cfg, jax.random.PRNGKey(0)))


def _shuffled_units(x: np.ndarray, layers, rng) -> np.ndarray:
    """``x`` with the hidden units of every layer randomly reordered (same function)."""
    out = x.copy()
    for lay, nxt in pairwise(layers):
        perm = rng.permutation(lay.n_units)
        out[lay.weight] = out[lay.weight][perm]
        out[lay.bias] = out[lay.bias][perm]
        out[nxt.weight] = out[nxt.weight][:, perm]
    return out


@pytest.mark.parametrize("name", ["burgers1d", "helmholtz2d", "hjb2d"])
def test_linear_layers_hold_every_weight_in_a_chain(name):
    cfg = ProblemConfig(width=8, depth=3, n_domain=16, n_boundary=8, n_initial=8)
    f = PINNObjectives.from_problem(build_problem(name, cfg, jax.random.PRNGKey(0)))
    layers = linear_layers(f)
    assert [lay.n_units for lay in layers] == [8, 8, 8, 1]
    assert all(lay.bias is not None for lay in layers)
    assert sum(lay.weight.size + lay.n_units for lay in layers) == f.vector_dim()
    # The positions really are those of the weights: change one, see it in the layer.
    x = np.zeros(f.vector_dim())
    x[layers[1].weight[2, 3]] = 1.0
    nn = f.params_from_vector(jnp.asarray(x)).nn_params
    linear = [m for m in jax.tree_util.tree_leaves(
        nn, is_leaf=lambda m: hasattr(m, "weight")) if hasattr(m, "weight")]
    assert float(linear[1].weight[2, 3]) == 1.0


def test_aligning_keeps_the_function_and_undoes_a_reordering(fit):
    layers = linear_layers(fit)
    rng = np.random.default_rng(0)
    a = rng.normal(size=fit.vector_dim())
    b = _shuffled_units(a, layers, rng)
    assert not np.allclose(a, b)
    np.testing.assert_allclose(
        population_objectives(fit, b[None]), population_objectives(fit, a[None]), rtol=1e-10
    )
    np.testing.assert_allclose(align_units(a, b, layers), a)
    c = rng.normal(size=fit.vector_dim())
    np.testing.assert_allclose(
        population_objectives(fit, align_units(a, c, layers)[None]),
        population_objectives(fit, c[None]),
        rtol=1e-10,
    )


def test_layer_scale_follows_fan_in(fit):
    layers = linear_layers(fit)
    s = layer_scale(layers, fit.vector_dim())
    assert np.sqrt(np.mean(s**2)) == pytest.approx(1.0)
    # First layer has fan-in 2, the others 8: steps 2x larger there.
    assert s[layers[0].weight[0, 0]] == pytest.approx(2 * s[layers[1].weight[0, 0]])


def _pairs(X: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    pop = Population.new("X", X)
    pop.set(SIGMA_KEY, sigma)
    return np.array([[pop[0], pop[1]]], dtype=object)


@pytest.mark.parametrize("recombination", ["units", "average"])
def test_aligned_crossover_mixes_whole_units(fit, recombination):
    layers = linear_layers(fit)
    n = fit.vector_dim()
    rng = np.random.default_rng(1)
    p1, p2 = rng.normal(size=n), rng.normal(size=n)
    cx = AlignedCrossover(layers, n, recombination=recombination)
    off = cx.do(None, _pairs(np.stack([p1, p2]), np.array([0.04, 0.01])),
                random_state=np.random.default_rng(2))
    c1, c2 = np.asarray(off.get("X"))
    q2 = align_units(p1, p2, layers)
    np.testing.assert_allclose(c1 + c2, p1 + q2)  # nothing created or lost
    np.testing.assert_allclose(np.asarray(off.get(SIGMA_KEY), dtype=float), [0.02, 0.02])
    if recombination == "units":
        owner = unit_index(layers, n)
        for u in range(owner.max() + 1):
            m = owner == u
            assert np.array_equal(c1[m], p1[m]) or np.array_equal(c1[m], q2[m])
        assert not np.array_equal(c1, p1) and not np.array_equal(c1, q2)


def test_mutation_moves_every_weight_and_adapts_sigma(fit):
    n = fit.vector_dim()
    parents = Population.new("X", np.zeros((2, n)))  # no sigma yet: starts at sigma_init
    parents_arr = np.array([[parents[0]], [parents[1]]], dtype=object)
    off = CopyParent(sigma_init=0.01).do(None, parents_arr)
    off = SelfAdaptiveGaussianMutation(sigma_init=0.01).do(
        None, off, random_state=np.random.default_rng(3)
    )
    X = np.asarray(off.get("X"))
    sigma = np.asarray(off.get(SIGMA_KEY), dtype=float)
    assert np.all(X != 0)
    assert not np.allclose(sigma, 0.01) and np.all(np.abs(np.log(sigma / 0.01)) < 0.5)
    np.testing.assert_allclose(X.std(axis=1), sigma, rtol=0.15)
    # The parents themselves are untouched (pymoo's NoCrossover would hand them over).
    np.testing.assert_array_equal(np.asarray(parents.get("X")), 0.0)


def test_registered_with_names_and_taxonomy():
    for name in NAMES:
        assert name in MOO_REGISTRY and is_moo(name)
        assert paradigm(name) == "bp_free"
        assert taxonomy_label(name) == "MOO/BP-free"
    assert optimizer_display_name("nsga2_sa_gm_without_x") == "NSGA-II (SA-GM)"
    assert optimizer_display_name("nsga2_sa_align") == "NSGA-II (AX+SA-GM)"
    opt = create_optimizer("nsga2_sa_align", seed=1, recombination="average", sigma_init=0.02)
    assert isinstance(opt, NSGA2SAAlignOptimizer)
    assert (opt.recombination, opt.sigma_init, opt.seed) == ("average", 0.02, 1)
    assert type(create_optimizer("nsga2_sa_gm_without_x")) is NSGA2SAGMWithoutXOptimizer


@pytest.mark.parametrize("cls", [NSGA2SAGMWithoutXOptimizer, NSGA2SAAlignOptimizer])
def test_runs_and_improves_on_burgers(fit, cls):
    x0 = np.asarray(fit.initial_vector())
    result = cls(seed=0, layer_scaled=True).minimize(
        fit, x0, Budget(max_steps=6, population_size=8)
    )
    assert result.mode == "moo"
    assert result.extras["population_params"].shape == (8, x0.size)
    assert result.extras["steps"] == 6
    start = population_objectives(fit, x0[None]).sum()
    assert float(np.sum(result.best_fitness)) <= start


@pytest.mark.parametrize("name", NAMES)
def test_runner_trains_each_variant(tmp_path, name):
    from src.train.runner import run_experiment

    with open(SMOKE_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["problem"].update(name="burgers1d", width=20, depth=3)
    cfg["optimizer"] = {"name": name, "kwargs": {}}
    cfg["budget"].update(max_steps=2, population_size=8)
    cfg.update(mode="moo", paradigm="bp_free", result_subdir="run", run_name="run")
    run_experiment(cfg, output_dir=tmp_path, wandb_mode="disabled")
    saved = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert saved["optimizer"] == name and saved["taxonomy"] == "MOO/BP-free"
    assert np.isfinite(saved["relative_l2"]) and saved["archive_size"] <= 9
