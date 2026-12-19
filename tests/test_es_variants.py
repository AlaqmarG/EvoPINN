"""xNES, Sep-CMA-ES, SNES, PGPE, LM-MA-ES and random search on a 20-d quadratic."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.optimizers.base import Budget
from src.optimizers.bp_free.init import initial_population
from src.optimizers.bp_free.soo import sep_cmaes
from src.optimizers.bp_free.soo.cmaes import CMAESOptimizer
from src.optimizers.bp_free.soo.lm_maes import LMMAESOptimizer, RankedLMMAES
from src.optimizers.bp_free.soo.openes import OpenESOptimizer
from src.optimizers.bp_free.soo.pgpe import PGPEOptimizer
from src.optimizers.bp_free.soo.random_search import RandomSearchOptimizer
from src.optimizers.bp_free.soo.sep_cmaes import SepCMAESOptimizer
from src.optimizers.bp_free.soo.snes import SNESOptimizer
from src.optimizers.bp_free.soo.xnes import FullMatrixXNES, XNESOptimizer

jax.config.update("jax_enable_x64", True)

DIM = 20
POP = 16
STEPS = 150
TARGET = jnp.linspace(-0.3, 0.3, DIM)
X0 = np.full(DIM, 0.4)

ES_CLASSES = [XNESOptimizer, SepCMAESOptimizer, SNESOptimizer, PGPEOptimizer, LMMAESOptimizer]
ALL_CLASSES = [*ES_CLASSES, RandomSearchOptimizer]
EXISTING_CLASSES = [CMAESOptimizer, OpenESOptimizer]


def quadratic(x):
    return jnp.sum((x - TARGET) ** 2)


def run(cls, seed, steps=STEPS, pop=POP, fitness=quadratic):
    return cls(seed=seed).minimize(fitness, X0, Budget(max_steps=steps, population_size=pop))


@pytest.fixture(scope="module", params=ALL_CLASSES, ids=lambda c: c.__name__)
def runs(request):
    cls = request.param
    return cls, run(cls, 0), run(cls, 0), run(cls, 1)


@pytest.mark.parametrize("cls", ES_CLASSES, ids=lambda c: c.__name__)
def test_es_lowers_the_quadratic(cls):
    res = run(cls, 0)
    assert np.isfinite(res.best_fitness)
    assert res.best_fitness < 0.5 * float(quadratic(X0))


def test_random_search_is_not_worse_than_the_start():
    res = run(RandomSearchOptimizer, 0)
    start = float(quadratic(X0))
    assert res.best_fitness <= start
    # 16 * 150 uniform draws in [-0.1, 0.1]^20 land well below the start (3.86).
    assert res.best_fitness < 0.9 * start


def test_same_seed_reproduces(runs):
    _, a, b, _ = runs
    np.testing.assert_array_equal(a.best_theta, b.best_theta)
    assert a.best_fitness == b.best_fitness
    assert a.history["total_loss"] == b.history["total_loss"]


def test_other_seed_differs(runs):
    _, a, _, c = runs
    assert not np.array_equal(a.best_theta, c.best_theta)
    assert a.history["total_loss"] != c.history["total_loss"]


def test_counts_evaluations(runs):
    _, a, _, _ = runs
    assert a.n_evals == STEPS * POP
    assert a.extras["steps"] == STEPS
    assert a.extras["population_size"] == POP
    assert len(a.history["total_loss"]) == STEPS


@pytest.mark.parametrize("cls", [*ALL_CLASSES, *EXISTING_CLASSES], ids=lambda c: c.__name__)
def test_best_theta_has_the_reported_fitness(cls):
    res = run(cls, 2, steps=40)
    assert res.best_theta.shape == (DIM,)
    assert float(quadratic(jnp.asarray(res.best_theta))) == pytest.approx(
        res.best_fitness, rel=1e-9, abs=1e-12
    )
    # The reported best is the best the run ever evaluated.
    assert res.best_fitness == pytest.approx(min(res.history["total_loss"]), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("cls", ES_CLASSES, ids=lambda c: c.__name__)
def test_first_generation_is_centred_on_x0_with_sigma_init(cls):
    sigma = 0.2
    seen: list[np.ndarray] = []

    def record(x):
        seen.append(np.asarray(x))

    def fitness(x):
        jax.debug.callback(record, x)
        return quadratic(x)

    cls(seed=0, sigma_init=sigma).minimize(fitness, X0, Budget(max_steps=1, population_size=512))
    pop = np.stack(seen)
    assert pop.shape == (512, DIM)
    assert np.abs(pop.mean(axis=0) - X0).max() < 0.06
    assert pop.std() == pytest.approx(sigma, rel=0.05)


def test_random_search_samples_the_shared_start_box():
    low, high = -0.2, 0.3
    seen: list[np.ndarray] = []

    def record(x):
        seen.append(np.asarray(x))

    def fitness(x):
        jax.debug.callback(record, x)
        return quadratic(x)

    opt = RandomSearchOptimizer(seed=4, init_low=low, init_high=high)
    opt.minimize(fitness, X0, Budget(max_steps=3, population_size=8))
    pop = np.stack(seen).reshape(3, 8, DIM)
    # Generation 1 is the shared start: x0, then the same uniform draws as DE, GA and PSO.
    np.testing.assert_array_equal(pop[0], initial_population(X0, 4, 8, low, high))
    # Later generations are fresh draws from the same box.
    assert not np.array_equal(pop[1], pop[2])
    for g in (1, 2):
        assert pop[g].min() >= low and pop[g].max() <= high


def test_pgpe_rejects_odd_population():
    with pytest.raises(ValueError):
        PGPEOptimizer().minimize(quadratic, X0, Budget(max_steps=1, population_size=7))


def test_lm_maes_survives_a_population_larger_than_the_dimension():
    # Unclipped evosax gives c_c = pop / d = 6.4 > 2 here and the mean turns NaN.
    res = run(LMMAESOptimizer, 0, steps=30, pop=128)
    assert np.all(np.isfinite(res.best_theta))
    assert np.isfinite(res.best_fitness)


def rotated_ellipsoid():
    """Condition number 1e4 along axes that mix all coordinates."""
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(DIM, DIM)))
    h = jnp.asarray(q @ np.diag(10.0 ** np.linspace(0, 4, DIM)) @ q.T)
    return lambda x: x @ h @ x


@pytest.mark.parametrize("cls", [XNESOptimizer, LMMAESOptimizer], ids=lambda c: c.__name__)
def test_matrix_methods_solve_a_rotated_ellipsoid(cls):
    """Unpatched evosax stops between 0.05 and 0.3 here."""
    res = run(cls, 0, steps=3000, pop=32, fitness=rotated_ellipsoid())
    assert res.best_fitness < 1e-6


def one_update(es, fitness):
    key = jax.random.PRNGKey(0)
    params = es.default_params
    population, state = es.ask(key, es.init(key, jnp.asarray(X0), params), params)
    return es.tell(key, population, jax.vmap(fitness)(population), state, params)[0]


def test_xnes_learns_correlations():
    B = np.asarray(one_update(FullMatrixXNES(32, X0), rotated_ellipsoid()).B)
    assert np.abs(B - np.diag(np.diag(B))).max() > 1e-4
    # The matrix exponential of a traceless matrix has determinant 1 (B starts at I).
    assert np.linalg.det(B) == pytest.approx(1.0, rel=1e-9)


def test_lm_maes_directions_depend_on_the_fitness():
    es, f = RankedLMMAES(32, X0), rotated_ellipsoid()
    up, down = one_update(es, f), one_update(es, lambda x: -f(x))
    assert not np.allclose(up.M, down.M)


@pytest.mark.parametrize("dim", [20, 50])
def test_sep_cmaes_rate_follows_the_dimension(dim, monkeypatch):
    seen = []
    monkeypatch.setattr(sep_cmaes, "run_distribution_based", lambda **kw: seen.append(kw))
    for power in (0.0, 1.0):
        SepCMAESOptimizer(cov_lr_power=power).minimize(
            quadratic, np.zeros(dim), Budget(max_steps=1, population_size=POP)
        )
    plain, scaled = (kw["es_params"] for kw in seen)
    assert float(plain.c_1) == pytest.approx(float(seen[0]["es"].default_params.c_1))
    assert float(scaled.c_1 / plain.c_1) == pytest.approx((dim + 2) / 3)
