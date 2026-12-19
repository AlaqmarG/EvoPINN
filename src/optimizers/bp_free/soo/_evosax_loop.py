"""Shared ask–eval–tell loop for evosax strategies (SOO/BP-free)."""

from __future__ import annotations

import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from src.metrics.front_history import front_snapshot_due, record_front_snapshot
from src.objectives import population_fitness, population_objectives
from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW, initial_population
from src.train.history import (
    emit_training_step,
    empty_loss_history,
    objective_keys_of,
    record_best_in_population,
)


def _snapshot_population(
    budget: Budget, fitness_fn: Any, population: jnp.ndarray, *, step: int, evals: int
) -> None:
    if hasattr(fitness_fn, "loss_vector") and front_snapshot_due(budget, step):
        record_front_snapshot(
            budget,
            step=step,
            evals=evals,
            F=population_objectives(fitness_fn, population),
            params=np.asarray(population),
        )


def _best_from_state(es: Any, state: Any) -> tuple[jnp.ndarray, float]:
    """Extract best member / fitness across evosax state layouts."""
    if hasattr(es, "get_best_solution"):
        try:
            best = es.get_best_solution(state)
            if isinstance(best, tuple) and len(best) == 2:
                return jnp.asarray(best[0]), float(best[1])
        except Exception:
            pass
    for attr_theta, attr_fit in (
        ("best_member", "best_fitness"),
        ("best_solution", "best_fitness"),
        ("mean", "best_fitness"),
    ):
        if hasattr(state, attr_theta) and hasattr(state, attr_fit):
            theta = getattr(state, attr_theta)
            fit = getattr(state, attr_fit)
            return jnp.asarray(theta), float(np.asarray(fit).reshape(()))
    if hasattr(state, "population") and hasattr(state, "fitness"):
        fit = np.asarray(state.fitness)
        idx = int(np.argmin(fit))
        return jnp.asarray(state.population[idx]), float(fit[idx])
    raise RuntimeError(f"Cannot extract best solution from state type {type(state)}")


# Stream of the keys that draw new interior points, apart from the strategy's own keys.
POINTS_STREAM = 7


def run_distribution_based(
    *,
    name: str,
    es: Any,
    fitness_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: np.ndarray,
    budget: Budget,
    seed: int = 0,
    init_low: float = INIT_LOW,
    init_high: float = INIT_HIGH,
    es_params: Any | None = None,
) -> RunResult:
    """Ask–eval–tell for CMA-ES / Open-ES style strategies.

    If ``fitness_fn.resample`` is set, every generation is scored on new interior
    points. A best member is then only the one with the easiest points, so the run
    returns the final mean of the search distribution, with its losses on the fixed
    training points like every other run.
    """
    key = jax.random.PRNGKey(seed)
    # Mean at member 0 of the shared BP-free start: x0, the default-initialized network.
    solution = jnp.asarray(initial_population(x0, seed, 1, init_low, init_high)[0])
    params = es_params if es_params is not None else es.default_params
    key, subkey = jax.random.split(key)
    state = es.init(subkey, solution, params)

    if hasattr(state, "mean"):
        state = state.replace(mean=solution)

    n_gen = budget.resolved_steps()
    pop_size = budget.population_size
    history: dict[str, list] = empty_loss_history(objective_keys_of(fitness_fn))
    n_evals = 0
    t0 = time.perf_counter()

    resample = bool(getattr(fitness_fn, "resample", False))
    objectives: Any = fitness_fn
    fixed_batch = getattr(fitness_fn, "batch", None)
    points_key = jax.random.fold_in(jax.random.PRNGKey(seed), POINTS_STREAM)
    draw = jax.jit(objectives.with_new_domain) if resample else None
    if draw is not None:
        if not hasattr(state, "mean"):
            raise ValueError(f"{name}: new points every generation need a mean to return")

        def eval_fn(pop):
            return jnp.asarray(population_fitness(objectives, pop))
    else:
        eval_fn = jax.jit(jax.vmap(fitness_fn))

    n_done = 0
    for gen in range(n_gen):
        key, key_ask, key_tell = jax.random.split(key, 3)
        if draw is not None:
            objectives.batch = draw(jax.random.fold_in(points_key, gen))
        population, state = es.ask(key_ask, state, params)
        fitness = eval_fn(population)
        fitness = jnp.asarray(fitness).reshape((population.shape[0],))
        state, _metrics = es.tell(key_tell, population, fitness, state, params)
        n_evals += int(population.shape[0])
        record_best_in_population(history, fitness_fn, population, fitness)
        emit_training_step(budget, history)
        _snapshot_population(budget, fitness_fn, population, step=gen + 1, evals=n_evals)
        n_done = gen + 1
        if budget.time_is_up(t0):
            break

    if draw is not None:
        objectives.batch = fixed_batch
        best_theta = jnp.asarray(state.mean)
        best_fit = float(population_fitness(objectives, best_theta[None])[0])
    else:
        best_theta, best_fit = _best_from_state(es, state)
        if history["total_loss"]:
            hist_best = min(history["total_loss"])
            if hist_best < best_fit:
                best_fit = hist_best
    return RunResult(
        best_theta=np.asarray(best_theta),
        best_fitness=float(best_fit),
        history=history,
        n_evals=n_evals,
        wall_time_s=time.perf_counter() - t0,
        optimizer_name=name,
        mode="soo",
        extras={
            "population_size": pop_size,
            "steps": n_done,
            "resample_domain": resample,
        },
    )


def run_population_based(
    *,
    name: str,
    es: Any,
    fitness_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: np.ndarray,
    budget: Budget,
    seed: int = 0,
    init_low: float = INIT_LOW,
    init_high: float = INIT_HIGH,
    es_params: Any | None = None,
) -> RunResult:
    """Ask–eval–tell for DE / GA / PSO (init needs population + fitness)."""
    if getattr(fitness_fn, "resample", False):
        # They keep members scored on earlier generations, which new points would make
        # incomparable.
        raise ValueError(f"{name}: cannot train on new interior points every generation")
    key = jax.random.PRNGKey(seed)
    pop_size = budget.population_size
    population = jnp.asarray(initial_population(x0, seed, pop_size, init_low, init_high))

    eval_fn = jax.jit(jax.vmap(fitness_fn))
    fitness = eval_fn(population)
    fitness = jnp.asarray(fitness).reshape((pop_size,))

    params = es_params if es_params is not None else es.default_params
    key, subkey = jax.random.split(key)
    state = es.init(subkey, population, fitness, params)

    n_gen = budget.resolved_steps()
    history: dict[str, list] = empty_loss_history(objective_keys_of(fitness_fn))
    n_evals = int(pop_size)
    t0 = time.perf_counter()
    record_best_in_population(history, fitness_fn, population, fitness)
    emit_training_step(budget, history)
    _snapshot_population(budget, fitness_fn, population, step=0, evals=n_evals)

    n_done = 0
    for gen in range(n_gen):
        key, key_ask, key_tell = jax.random.split(key, 3)
        population, state = es.ask(key_ask, state, params)
        fitness = eval_fn(population)
        fitness = jnp.asarray(fitness).reshape((population.shape[0],))
        state, _metrics = es.tell(key_tell, population, fitness, state, params)
        n_evals += int(population.shape[0])
        record_best_in_population(history, fitness_fn, population, fitness)
        emit_training_step(budget, history)
        _snapshot_population(budget, fitness_fn, population, step=gen + 1, evals=n_evals)
        n_done = gen + 1
        if budget.time_is_up(t0):
            break

    best_theta, best_fit = _best_from_state(es, state)
    if history["total_loss"]:
        hist_best = min(history["total_loss"])
        if hist_best < best_fit:
            best_fit = hist_best
    return RunResult(
        best_theta=np.asarray(best_theta),
        best_fitness=float(best_fit),
        history=history,
        n_evals=n_evals,
        wall_time_s=time.perf_counter() - t0,
        optimizer_name=name,
        mode="soo",
        extras={
            "population_size": pop_size,
            "steps": n_done,
        },
    )
