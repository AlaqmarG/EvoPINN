"""Shared ask–eval–tell loop for evosax strategies (SOO/BP-free)."""

from __future__ import annotations

import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from src.metrics.front_history import front_snapshot_due, record_front_snapshot
from src.optimizers.base import Budget, RunResult
from src.utils.viz.loss_history import (
    emit_training_step,
    empty_loss_history,
    record_best_in_population,
)
from src.utils.viz.objective_space import (
    DEFAULT_TRAJECTORY_STRIDE,
    build_trajectory,
    nondominated_population_objectives,
    population_objectives,
)


def _track_population_objectives(
    fitness_fn: Any,
    population: jnp.ndarray,
    fronts_per_step: list[np.ndarray],
) -> None:
    if hasattr(fitness_fn, "loss_vector"):
        fronts_per_step.append(nondominated_population_objectives(fitness_fn, population))


def _snapshot_population(
    budget: Budget, fitness_fn: Any, population: jnp.ndarray, *, step: int, evals: int
) -> None:
    if hasattr(fitness_fn, "loss_vector") and front_snapshot_due(budget, evals):
        record_front_snapshot(
            budget,
            step=step,
            evals=evals,
            F=population_objectives(fitness_fn, population),
            params=np.asarray(population),
        )


def _objective_extras(
    fitness_fn: Any,
    population: jnp.ndarray,
    fronts_per_step: list[np.ndarray],
    *,
    stride: int = DEFAULT_TRAJECTORY_STRIDE,
) -> dict[str, Any]:
    if not hasattr(fitness_fn, "loss_vector") or not fronts_per_step:
        return {}
    trajectory, step_indices = build_trajectory(fronts_per_step, stride=stride)
    final_front = nondominated_population_objectives(fitness_fn, population)
    return {
        "population_F": final_front,
        "objective_trajectory": trajectory,
        "objective_trajectory_steps": step_indices,
    }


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


def run_distribution_based(
    *,
    name: str,
    es: Any,
    fitness_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: np.ndarray,
    budget: Budget,
    seed: int = 0,
    es_params: Any | None = None,
) -> RunResult:
    """Ask–eval–tell for CMA-ES / Open-ES style strategies."""
    key = jax.random.PRNGKey(seed)
    solution = jnp.asarray(x0)
    params = es_params if es_params is not None else es.default_params
    key, subkey = jax.random.split(key)
    state = es.init(subkey, solution, params)

    if hasattr(state, "mean"):
        state = state.replace(mean=solution)

    n_gen = budget.resolved_steps()
    pop_size = budget.population_size
    history: dict[str, list] = empty_loss_history()
    fronts_per_step: list[np.ndarray] = []
    n_evals = 0
    t0 = time.perf_counter()

    eval_fn = jax.jit(jax.vmap(fitness_fn))

    for gen in range(n_gen):
        key, key_ask, key_tell = jax.random.split(key, 3)
        population, state = es.ask(key_ask, state, params)
        fitness = eval_fn(population)
        fitness = jnp.asarray(fitness).reshape((population.shape[0],))
        state, _metrics = es.tell(key_tell, population, fitness, state, params)
        n_evals += int(population.shape[0])
        record_best_in_population(history, fitness_fn, population, fitness)
        emit_training_step(budget, history)
        _track_population_objectives(fitness_fn, population, fronts_per_step)
        _snapshot_population(budget, fitness_fn, population, step=gen + 1, evals=n_evals)
        if budget.max_evals is not None and n_evals >= budget.max_evals:
            break
        if budget.max_seconds is not None and (time.perf_counter() - t0) >= budget.max_seconds:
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
            "steps": n_gen,
            **_objective_extras(fitness_fn, population, fronts_per_step),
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
    sigma_init: float = 0.1,
    es_params: Any | None = None,
) -> RunResult:
    """Ask–eval–tell for DE / GA / PSO (init needs population + fitness)."""
    key = jax.random.PRNGKey(seed)
    pop_size = budget.population_size
    dim = int(np.asarray(x0).size)
    key, key_init = jax.random.split(key)
    noise = jax.random.normal(key_init, (pop_size, dim))
    population = jnp.asarray(x0)[None, :] + sigma_init * noise
    population = population.at[0].set(jnp.asarray(x0))

    eval_fn = jax.jit(jax.vmap(fitness_fn))
    fitness = eval_fn(population)
    fitness = jnp.asarray(fitness).reshape((pop_size,))

    params = es_params if es_params is not None else es.default_params
    key, subkey = jax.random.split(key)
    state = es.init(subkey, population, fitness, params)

    n_gen = budget.resolved_steps()
    history: dict[str, list] = empty_loss_history()
    fronts_per_step: list[np.ndarray] = []
    n_evals = int(pop_size)
    t0 = time.perf_counter()
    record_best_in_population(history, fitness_fn, population, fitness)
    emit_training_step(budget, history)
    _track_population_objectives(fitness_fn, population, fronts_per_step)
    _snapshot_population(budget, fitness_fn, population, step=0, evals=n_evals)

    for gen in range(n_gen):
        key, key_ask, key_tell = jax.random.split(key, 3)
        population, state = es.ask(key_ask, state, params)
        fitness = eval_fn(population)
        fitness = jnp.asarray(fitness).reshape((population.shape[0],))
        state, _metrics = es.tell(key_tell, population, fitness, state, params)
        n_evals += int(population.shape[0])
        record_best_in_population(history, fitness_fn, population, fitness)
        emit_training_step(budget, history)
        _track_population_objectives(fitness_fn, population, fronts_per_step)
        _snapshot_population(budget, fitness_fn, population, step=gen + 1, evals=n_evals)
        if budget.max_evals is not None and n_evals >= budget.max_evals:
            break
        if budget.max_seconds is not None and (time.perf_counter() - t0) >= budget.max_seconds:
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
            "steps": n_gen,
            **_objective_extras(fitness_fn, population, fronts_per_step),
        },
    )
