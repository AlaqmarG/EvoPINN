"""Collocation points (``src.sampling``, ``problem.sampling``): how they are spread, when
they change, and which optimizers can follow them."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

jax.config.update("jax_enable_x64", True)

from src.metrics.testset import config_for_test_set
from src.objectives import PINNObjectives, population_fitness
from src.optimizers.base import Budget
from src.optimizers.bp.optimizers import AdamOptimizer
from src.optimizers.bp_free.soo.de import DEOptimizer
from src.optimizers.bp_free.soo.openes import OpenESOptimizer
from src.problems import PROBLEM_REGISTRY
from src.problems.base import ProblemConfig, build_problem
from src.problems.hjb import gaussian_region
from src.sampling import (
    POINT_SAMPLERS,
    Fixed,
    Region,
    Resample,
    Sampling,
    make_points,
    make_sampling,
)

SMOKE_CONFIG = "configs/smoke/burgers1d/soo/bp/adam/adam_seed2.yaml"


def _bundle(name: str = "burgers1d", sampling: Sampling | None = None, n: int = 64):
    cfg = ProblemConfig(
        width=8, depth=2, n_domain=n, n_boundary=32, n_initial=32, sampling=sampling
    )
    return build_problem(name, cfg, jax.random.PRNGKey(0))


def _fitness(name: str = "burgers1d", sampling: Sampling | None = None) -> PINNObjectives:
    fit = PINNObjectives.from_problem(_bundle(name, sampling))
    return fit.with_weights(jnp.ones(fit.n_objectives()))


# How points are spread.


@pytest.mark.parametrize("points", sorted(POINT_SAMPLERS))
def test_point_samplers_fill_the_unit_cube(points):
    sampler = make_points(points)
    rng = np.random.default_rng(0)
    u = sampler.unit(rng, 64, 3)
    assert u.shape == (64, 3) and np.all((u >= 0) & (u < 1))
    assert not np.allclose(u, sampler.unit(rng, 64, 3))  # a new draw each time


def test_latin_hypercube_puts_one_point_in_every_slice():
    u = make_points("lhs").unit(np.random.default_rng(0), 50, 2)
    for coord in u.T:
        np.testing.assert_array_equal(np.sort(np.floor(coord * 50)), np.arange(50))


def test_regions_map_the_unit_cube():
    box = Region.box([0.0, -1.0], [1.0, 1.0])
    np.testing.assert_allclose(box.from_unit(np.array([[0.5, 0.25]])), [[0.5, -0.5]])
    x = make_points("lhs").draw(np.random.default_rng(0), 4000, gaussian_region(2, 1.0))
    assert x.shape == (4000, 3) and 0 <= x[:, 0].min() and x[:, 0].max() <= 1
    np.testing.assert_allclose(x[:, 1:].mean(0), 0, atol=0.01)
    np.testing.assert_allclose(x[:, 1:].std(0), 1, atol=0.01)


# When the points change.


def test_make_sampling_reads_the_config():
    assert make_sampling(None) is None
    default = make_sampling({})
    assert isinstance(default, Fixed) and default.points.name == "uniform"
    res = make_sampling({"name": "resample", "points": "sobol", "every": 5})
    assert isinstance(res, Resample) and res.describe() == {
        "name": "resample",
        "points": "sobol",
        "every": 5,
    }
    for bad in ({"name": "rad"}, {"points": "grid"}, {"name": "fixed", "every": 2},
                {"name": "resample", "every": 0}):
        with pytest.raises(ValueError):
            make_sampling(bad)


def test_fixed_keeps_and_resample_redraws_every_k_steps():
    rng, region = np.random.default_rng(0), Region.box([0.0], [1.0])
    pts = Fixed().initial(rng, 8, region)
    assert all(Fixed().update(rng, s, pts, region) is None for s in range(5))
    every2 = Resample(every=2)
    new = [every2.update(rng, s, pts, region) for s in range(5)]
    assert [n is not None for n in new] == [False, False, True, False, True]
    third = new[2]
    assert third is not None and third.shape == pts.shape and not np.allclose(third, pts)


def test_edges_are_evenly_spaced_on_the_lines_of_a_box():
    region = Region.box([0.0, -1.0], [1.0, 1.0], time_first=True)
    pts = region.edges(initial=256, boundary=100)
    assert pts.shape == (456, 2)
    initial, left, right = pts[:256], pts[256:356], pts[356:]
    np.testing.assert_array_equal(initial[:, 0], 0.0)
    np.testing.assert_allclose(initial[:, 1], np.linspace(-1, 1, 256))
    for line, x in ((left, -1.0), (right, 1.0)):
        np.testing.assert_array_equal(line[:, 1], x)
        np.testing.assert_allclose(line[:, 0], np.linspace(0, 1, 100))
    # A steady 2-D box has four sides and no initial line.
    square = Region.box([0.0, 0.0], [1.0, 1.0])
    assert square.edges(boundary=5).shape == (20, 2)
    with pytest.raises(ValueError, match="time"):
        square.edges(initial=5)
    with pytest.raises(ValueError, match="2-D"):
        Region.box([0.0] * 3, [1.0] * 3, time_first=True).edges(initial=4)
    with pytest.raises(ValueError, match="box"):
        gaussian_region(2, 1.0).edges(boundary=4)


def test_edge_points_stay_when_the_rest_is_redrawn():
    region = Region.box([0.0, -1.0], [1.0, 1.0], time_first=True)
    edges = {"initial": 6, "boundary": 4}
    rng = np.random.default_rng(0)
    pts = Fixed("lhs", edges=edges).initial(rng, 30, region)
    np.testing.assert_array_equal(pts[16:], region.edges(**edges))
    new = Resample(edges=edges).update(rng, 1, pts, region)
    assert new is not None
    np.testing.assert_array_equal(new[16:], pts[16:])
    assert not np.allclose(new[:16], pts[:16])
    sampling = make_sampling({"edges": edges})
    assert sampling is not None and sampling.describe() == {
        "name": "fixed", "points": "uniform", "edges": edges
    }
    with pytest.raises(ValueError, match="none of the"):
        Fixed(edges=edges).initial(rng, 14, region)
    with pytest.raises(ValueError, match="initial and boundary"):
        make_sampling({"edges": {"inside": 3}})


# The starting points of a problem.


def test_lhs_points_replace_only_the_interior_ones():
    plain, lhs = _bundle(), _bundle(sampling=Fixed("lhs"))
    pts = np.asarray(lhs.interior_points)
    for coord, (lo, hi) in zip(pts.T, [(0.0, 1.0), (-1.0, 1.0)]):
        np.testing.assert_array_equal(np.sort(np.floor((coord - lo) / (hi - lo) * 64)), np.arange(64))
    assert not np.allclose(pts, plain.interior_points)
    for field in ("border", "initial"):
        np.testing.assert_array_equal(getattr(plain.data, field), getattr(lhs.data, field))
    np.testing.assert_array_equal(_bundle(sampling=Fixed("lhs")).interior_points, pts)


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_every_problem_takes_sampled_points(name):
    plain, lhs = _bundle(name), _bundle(name, Fixed("lhs"))
    a, b = np.asarray(plain.interior_points), np.asarray(lhs.interior_points)
    assert a.shape == b.shape and a.dtype == b.dtype and not np.allclose(a, b)
    if plain.region is None:  # a box: the same one
        assert np.all(b.min(0) >= a.min(0) - 0.2) and np.all(b.max(0) <= a.max(0) + 0.2)


def test_test_points_ignore_the_training_sampling():
    cfg = ProblemConfig(n_domain=10_000, sampling=Fixed("lhs"))
    test = config_for_test_set(cfg)
    assert test.sampling is None and test.n_domain == 40_000


# The objectives.


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_residuals_square_to_the_pde_loss(name):
    fit = _fitness(name)
    theta = jnp.asarray(fit.initial_vector())
    r = fit.residuals(theta, fit.batch.domain_batch)
    assert r.shape == (fit.batch.domain_batch.shape[0],)
    pde = fit.with_weights(jnp.eye(fit.n_objectives())[0])(theta)
    assert float(jnp.mean(r**2)) == pytest.approx(float(pde), rel=1e-10)


def test_losses_follow_the_points_given_after_compiling():
    fit = _fitness()
    theta = jnp.asarray(fit.initial_vector())[None]
    on_fixed = population_fitness(fit, theta)
    fixed = fit.batch
    new = Resample().points.draw(np.random.default_rng(1), 64, fit.problem.interior_region())
    fit.batch = fit.with_domain(new)
    on_new = population_fitness(fit, theta)
    assert not np.allclose(on_fixed, on_new)
    np.testing.assert_allclose(on_new, np.asarray(fit(theta[0])).reshape(1))
    for field in ("border_batch", "initial_batch"):
        assert getattr(fit.batch, field) is getattr(fixed, field)
    fit.batch = fixed
    np.testing.assert_allclose(population_fitness(fit, theta), on_fixed)


# The optimizers.


def test_openes_returns_its_mean_scored_on_the_starting_points():
    fit = _fitness(sampling=Resample())
    fixed = fit.batch
    x0 = np.asarray(fit.initial_vector())
    result = OpenESOptimizer(seed=0).minimize(fit, x0, Budget(max_steps=3, population_size=8))
    assert result.extras["sampling"] == {"name": "resample", "points": "uniform", "every": 1}
    assert fit.batch is fixed
    expected = float(population_fitness(fit, jnp.asarray(result.best_theta)[None])[0])
    assert result.best_fitness == pytest.approx(expected)
    assert len(result.history["total_loss"]) == 3


@pytest.mark.parametrize("sampling", [None, Fixed("lhs")])
def test_openes_on_points_that_stay_is_repeatable(sampling):
    runs = []
    for _ in range(2):
        fit = _fitness(sampling=sampling)
        runs.append(
            OpenESOptimizer(seed=0).minimize(
                fit, np.asarray(fit.initial_vector()), Budget(max_steps=3, population_size=8)
            )
        )
    np.testing.assert_array_equal(runs[0].best_theta, runs[1].best_theta)


def test_adam_follows_new_points_and_returns_its_last_network():
    budget = Budget(max_steps=4, population_size=1)
    runs = {}
    for name, sampling in (("fixed", Fixed()), ("resample", Resample())):
        fit = _fitness(sampling=sampling)
        fixed = fit.batch
        runs[name] = AdamOptimizer(seed=0).minimize(fit, np.asarray(fit.initial_vector()), budget)
        assert fit.batch is fixed
    res = runs["resample"]
    np.testing.assert_array_equal(res.best_theta, res.extras["final_theta"])
    assert float(res.best_fitness) == pytest.approx(res.extras["final_fitness"])
    # Step 0 uses the starting points; later steps use new ones.
    fixed_hist, new_hist = runs["fixed"].history["total_loss"], res.history["total_loss"]
    assert fixed_hist[0] == pytest.approx(new_hist[0])
    assert not np.allclose(fixed_hist[1:], new_hist[1:])


def test_population_methods_refuse_points_that_change():
    fit = _fitness(sampling=Resample())
    with pytest.raises(ValueError, match="change"):
        DEOptimizer(seed=0).minimize(
            fit, np.asarray(fit.initial_vector()), Budget(max_steps=2, population_size=8)
        )


def _config(method: str, sampling: dict | None) -> dict:
    with open(SMOKE_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["problem"].update(name="burgers1d", width=20, depth=3, sampling=sampling)
    cfg["optimizer"] = {"name": method, "kwargs": {}}
    cfg["budget"].update(max_steps=2, population_size=8)
    cfg.update(mode="soo", paradigm="bp_free", result_subdir="run", run_name="run")
    return cfg


@pytest.mark.parametrize(
    ("method", "sampling"),
    [
        ("openes", {"name": "resample"}),
        ("adam", {"name": "fixed", "points": "lhs"}),
        ("adam", {"name": "resample", "every": 2}),
    ],
)
def test_runner_trains_with_a_sampling(tmp_path, method, sampling):
    from src.train.runner import run_experiment

    cfg = _config(method, sampling)
    if method == "adam":
        cfg["paradigm"] = "bp"
    run_experiment(cfg, output_dir=tmp_path, wandb_mode="disabled")
    saved = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert np.isfinite(saved["best_fitness"])
    assert saved["best_fitness"] == pytest.approx(saved["residuals"]["total"])


@pytest.mark.parametrize("method", ["lbfgs", "de", "nsga2"])
def test_runner_refuses_points_that_change_for_other_methods(tmp_path, method):
    from src.train.runner import run_experiment

    with pytest.raises(ValueError, match="changes the points"):
        run_experiment(
            _config(method, {"name": "resample"}), output_dir=tmp_path, wandb_mode="disabled"
        )

