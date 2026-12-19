"""pymoo runs (MOO/BP-free, and GA with SBX+PM for SOO) on flat PINN weights."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem

from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW, initial_population


class _PymooTrainingCallback(Callback):
    """Per generation: loss history, logged metrics, front snapshots, time limit."""

    def __init__(self, budget: Any, *, fitness: Any, moo: bool = True) -> None:
        super().__init__()
        from src.train.history import empty_loss_history, objective_keys_of

        self.budget = budget
        self.fitness = fitness
        self.moo = moo
        self.history = empty_loss_history(objective_keys_of(fitness))
        self.t0 = time.perf_counter()
        self.last_gen = 0  # generations completed after the initial population

    def notify(self, algorithm) -> None:
        from pymoo.core.termination import Termination

        from src.metrics.front_history import front_snapshot_due, record_front_snapshot
        from src.objectives import population_objectives
        from src.train.history import (
            append_objectives_to_history,
            emit_training_step,
            log_step_due,
            moo_step_metrics,
            record_best_in_population,
        )

        pop = algorithm.pop
        if pop is None:
            return
        pop_f = pop.get("F")
        if pop_f is None:
            return
        pop_x = np.asarray(pop.get("X"), dtype=float).reshape(len(pop), -1)
        # Generations completed after the initial population (which is generation 0).
        gen = int(algorithm.n_gen or 0) - 1
        evals = int(algorithm.evaluator.n_eval or 0)
        self.last_gen = gen
        if self.moo:
            pop_f = np.asarray(pop_f, dtype=float).reshape(len(pop), -1)
            if front_snapshot_due(self.budget, gen):
                record_front_snapshot(self.budget, step=gen, evals=evals, F=pop_f, params=pop_x)
            append_objectives_to_history(self.history, pop_f[int(np.argmin(pop_f.sum(axis=1)))])
            extra = None
            if log_step_due(self.budget, len(self.history["total_loss"])):
                extra = moo_step_metrics(self.budget, pop_f)
            emit_training_step(self.budget, self.history, extra_metrics=extra)
        else:
            pop_f = np.asarray(pop_f, dtype=float).reshape(-1)
            if front_snapshot_due(self.budget, gen):
                record_front_snapshot(
                    self.budget,
                    step=gen,
                    evals=evals,
                    F=population_objectives(self.fitness, pop_x),
                    params=pop_x,
                )
            record_best_in_population(self.history, self.fitness, pop_x, pop_f)
            emit_training_step(self.budget, self.history)
        if self.budget.time_is_up(self.t0) and isinstance(algorithm.termination, Termination):
            algorithm.termination.force_termination = True


def _use_shared_init(
    algorithm: Any, *, x0: np.ndarray, seed: int, low: float, high: float
) -> None:
    """Start ``algorithm`` from the shared BP-free population (member 0 is ``x0``).

    NSGA-II/III and GA read their sampling from ``algorithm.initialization``;
    MOPSO-CD reads ``algorithm.sampling``. Both are set when present.
    """
    from pymoo.core.sampling import Sampling

    class SharedInit(Sampling):
        # pymoo's abstract _do has an empty body, so its return type reads as None.
        def _do(  # pyright: ignore[reportIncompatibleMethodOverride]
            self, problem, n_samples, *args, random_state=None, **kwargs
        ):
            X = initial_population(x0, seed, n_samples, low, high)
            return np.clip(X, problem.xl, problem.xu)

    sampling = SharedInit()
    found = False
    init = getattr(algorithm, "initialization", None)
    if init is not None and hasattr(init, "sampling"):
        init.sampling = sampling
        found = True
    if hasattr(algorithm, "sampling"):
        algorithm.sampling = sampling
        found = True
    if not found:
        raise TypeError(f"cannot set the initial population of {type(algorithm).__name__}")


class FlatPINNProblem(Problem):
    """pymoo Problem over flat NN weights; the whole population is evaluated in one
    batched (``jax.vmap``) call."""

    def __init__(
        self,
        n_var: int,
        n_obj: int,
        batch_fn: Callable[[np.ndarray], np.ndarray],
        xl: float = -2.0,
        xu: float = 2.0,
    ):
        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=0, xl=xl, xu=xu)
        self._batch_fn = batch_fn

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = np.asarray(self._batch_fn(np.asarray(x, dtype=float))).reshape(len(x), self.n_obj)


def _run(problem: Problem, algorithm: Any, budget: Any, callback: Any, seed: int) -> Any:
    """``budget.resolved_steps()`` generations after the initial population (pymoo
    counts the initial population as generation 1)."""
    from pymoo.optimize import minimize

    return minimize(
        problem,
        algorithm,
        ("n_gen", budget.resolved_steps() + 1),
        seed=seed,
        verbose=False,
        save_history=False,
        callback=callback,
    )


def _final_population(res: Any) -> tuple[np.ndarray, np.ndarray]:
    pop = res.algorithm.pop
    X = np.asarray(pop.get("X"), dtype=float).reshape(len(pop), -1)
    F = np.asarray(pop.get("F"), dtype=float).reshape(len(pop), -1)
    return X, F


def run_pymoo(
    *,
    name: str,
    algorithm: Any,
    fitness: Any,
    x0: np.ndarray,
    budget: Any,
    seed: int = 0,
    xl: float = -2.0,
    xu: float = 2.0,
    init_low: float = INIT_LOW,
    init_high: float = INIT_HIGH,
) -> Any:
    """MOO/BP-free run; returns the final population (the runner scores its archive)."""
    from src.metrics.pareto import nondominated_mask, pick_min_total
    from src.objectives import population_objectives
    from src.optimizers.base import RunResult

    n_var = int(np.asarray(x0).size)
    n_obj = int(fitness.n_objectives())
    problem = FlatPINNProblem(
        n_var=n_var,
        n_obj=n_obj,
        batch_fn=lambda X: population_objectives(fitness, X),
        xl=xl,
        xu=xu,
    )
    _use_shared_init(algorithm, x0=x0, seed=seed, low=init_low, high=init_high)

    train_cb = _PymooTrainingCallback(budget, fitness=fitness, moo=True)
    res = _run(problem, algorithm, budget, train_cb, seed)
    wall = time.perf_counter() - train_cb.t0

    X, F = _final_population(res)
    nd = nondominated_mask(F)
    best = int(np.flatnonzero(nd)[pick_min_total(F[nd])])
    return RunResult(
        best_theta=X[best],
        best_fitness=F[best],
        history=train_cb.history,
        n_evals=int(res.algorithm.evaluator.n_eval),
        wall_time_s=wall,
        optimizer_name=name,
        mode="moo",
        extras={
            "pareto_params": X[nd],
            "pareto_F": F[nd],
            "population_F": F,
            "population_params": X,
            "population_size": budget.population_size,
            "steps": train_cb.last_gen,
        },
    )


def run_pymoo_soo(
    *,
    name: str,
    algorithm: Any,
    fitness: Any,
    x0: np.ndarray,
    budget: Any,
    seed: int = 0,
    xl: float = -2.0,
    xu: float = 2.0,
    init_low: float = INIT_LOW,
    init_high: float = INIT_HIGH,
) -> Any:
    """Single-objective pymoo run (e.g. GA with SBX+PM) on the weighted sum."""
    from src.objectives import population_fitness
    from src.optimizers.base import RunResult

    n_var = int(np.asarray(x0).size)
    problem = FlatPINNProblem(
        n_var=n_var,
        n_obj=1,
        batch_fn=lambda X: population_fitness(fitness, X),
        xl=xl,
        xu=xu,
    )
    _use_shared_init(algorithm, x0=x0, seed=seed, low=init_low, high=init_high)

    train_cb = _PymooTrainingCallback(budget, fitness=fitness, moo=False)
    res = _run(problem, algorithm, budget, train_cb, seed)
    wall = time.perf_counter() - train_cb.t0

    F = np.asarray(res.F, dtype=float).reshape(-1)
    X = np.asarray(res.X, dtype=float).reshape(len(F), -1)
    best = int(np.argmin(F))
    return RunResult(
        best_theta=X[best],
        best_fitness=float(F[best]),
        history=train_cb.history,
        n_evals=int(res.algorithm.evaluator.n_eval),
        wall_time_s=wall,
        optimizer_name=name,
        mode="soo",
        extras={
            "population_size": budget.population_size,
            "steps": train_cb.last_gen,
        },
    )
