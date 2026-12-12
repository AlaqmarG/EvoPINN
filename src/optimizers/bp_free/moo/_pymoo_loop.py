"""Shared pymoo problem wrapper for PINN multi-objective fitness."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem


class _PymooTrainingCallback(Callback):
    """Record loss history and stream steps to ``budget.step_callback`` each generation."""

    def __init__(self, budget: Any, *, fitness: Any | None = None, moo: bool = True) -> None:
        super().__init__()
        from src.utils.viz.loss_history import empty_loss_history
        from src.utils.viz.objective_space import (
            nondominated_from_objectives,
            nondominated_population_objectives,
        )

        self.budget = budget
        self.fitness = fitness
        self.moo = moo
        self.history = empty_loss_history()
        self.fronts_per_step: list[np.ndarray] = []
        self._nondominated_from_objectives = nondominated_from_objectives
        self._nondominated_population_objectives = nondominated_population_objectives

    def notify(self, algorithm) -> None:
        from src.metrics.front_history import front_snapshot_due, record_front_snapshot
        from src.utils.viz.loss_history import (
            append_objectives_to_history,
            append_terms_to_history,
            emit_training_step,
        )

        pop = algorithm.pop
        pop_f = pop.get("F")
        if pop_f is None:
            return
        pop_f = np.asarray(pop_f, dtype=float)
        # Generations completed (the initial population is generation 0).
        gen, evals = int(algorithm.n_gen) - 1, int(algorithm.evaluator.n_eval)
        if self.moo:
            if pop_f.ndim == 1:
                pop_f = pop_f.reshape(1, -1)
            if front_snapshot_due(self.budget, evals):
                record_front_snapshot(
                    self.budget, step=gen, evals=evals, F=pop_f, params=pop.get("X")
                )
            front = self._nondominated_from_objectives(pop_f)
            self.fronts_per_step.append(front)
            scores = pop_f.sum(axis=1)
            append_objectives_to_history(self.history, pop_f[int(np.argmin(scores))])
            mo_extra: dict[str, float] | None = None
            random_ref = getattr(self.budget, "mo_random_reference", None)
            if random_ref is not None and front.size:
                from src.metrics.pareto import mo_front_metrics

                mo_extra = mo_front_metrics(front, random_ref)
            emit_training_step(self.budget, self.history, extra_metrics=mo_extra)
            return
        else:
            import jax.numpy as jnp

            pop_f = pop_f.reshape(-1)
            pop_x = np.asarray(pop.get("X"), dtype=float)
            if pop_x.ndim == 1:
                pop_x = pop_x.reshape(1, -1)
            if self.fitness is not None and front_snapshot_due(self.budget, evals):
                from src.utils.viz.objective_space import population_objectives

                record_front_snapshot(
                    self.budget,
                    step=gen,
                    evals=evals,
                    F=population_objectives(self.fitness, pop_x),
                    params=pop_x,
                )
            self.fronts_per_step.append(
                self._nondominated_population_objectives(self.fitness, pop_x)
            )
            best_idx = int(np.argmin(pop_f))
            if self.fitness is not None and hasattr(self.fitness, "evaluate_terms"):
                append_terms_to_history(
                    self.history,
                    self.fitness.evaluate_terms(jnp.asarray(pop_x[best_idx])),
                )
            else:
                append_terms_to_history(
                    self.history,
                    {
                        "dyn_loss": float("nan"),
                        "initial_condition": float("nan"),
                        "boundary_loss": float("nan"),
                        "total_loss": float(pop_f[best_idx]),
                    },
                )
        emit_training_step(self.budget, self.history)


class FlatPINNProblem(Problem):
    """pymoo Problem: minimize (L_pde, L_ic, L_bc) over flat NN weights."""

    def __init__(
        self,
        n_var: int,
        n_obj: int,
        eval_fn: Callable[[np.ndarray], np.ndarray],
        xl: float = -2.0,
        xu: float = 2.0,
    ):
        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=0, xl=xl, xu=xu)
        self._eval_fn = eval_fn

    def _evaluate(self, x, out, *args, **kwargs):
        # x: (n_pop, n_var)
        f = np.zeros((x.shape[0], self.n_obj), dtype=float)
        for i in range(x.shape[0]):
            f[i] = np.asarray(self._eval_fn(x[i]), dtype=float).reshape(self.n_obj)
        out["F"] = f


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
    sigma_init: float = 0.1,
) -> Any:
    import time

    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize

    from src.optimizers.base import RunResult
    from src.utils.viz.objective_space import (
        DEFAULT_TRAJECTORY_STRIDE,
        build_trajectory,
    )

    n_var = int(np.asarray(x0).size)
    n_obj = int(np.asarray(fitness(np.asarray(x0))).size)
    eval_np = fitness.as_numpy_fn()
    problem = FlatPINNProblem(n_var=n_var, n_obj=n_obj, eval_fn=eval_np, xl=xl, xu=xu)

    n_gen = budget.resolved_steps()
    pop_size = budget.population_size

    # Seed initial population around x0
    class AroundX0(FloatRandomSampling):
        def _do(self, problem, n_samples, **kwargs):
            rng = np.random.default_rng(seed)
            X = np.asarray(x0)[None, :] + sigma_init * rng.normal(size=(n_samples, n_var))
            X[0] = np.asarray(x0)
            X = np.clip(X, problem.xl, problem.xu)
            return X

    if hasattr(algorithm, "sampling"):
        algorithm.sampling = AroundX0()

    t0 = time.perf_counter()
    train_cb = _PymooTrainingCallback(budget, moo=True)
    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
        save_history=True,
        callback=train_cb,
    )
    wall = time.perf_counter() - t0

    # Collect Pareto front
    F = np.asarray(res.F, dtype=float)
    X = np.asarray(res.X, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
        X = X.reshape(1, -1)

    # Select compromise solution: minimize sum of normalized objectives
    f_min = F.min(axis=0)
    f_max = F.max(axis=0)
    denom = np.where(f_max - f_min < 1e-12, 1.0, f_max - f_min)
    F_norm = (F - f_min) / denom
    scores = F_norm.sum(axis=1)
    best_idx = int(np.argmin(scores))
    best_theta = X[best_idx]
    best_fitness = F[best_idx]

    history = train_cb.history
    fronts_per_step = train_cb.fronts_per_step

    trajectory, step_indices = build_trajectory(fronts_per_step, stride=DEFAULT_TRAJECTORY_STRIDE)

    n_evals = pop_size * n_gen
    return RunResult(
        best_theta=best_theta,
        best_fitness=best_fitness,
        history=history,
        n_evals=n_evals,
        wall_time_s=wall,
        optimizer_name=name,
        mode="moo",
        extras={
            "pareto_params": X,
            "pareto_F": F,
            "population_size": pop_size,
            "steps": n_gen,
            "objective_trajectory": trajectory,
            "objective_trajectory_steps": step_indices,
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
    sigma_init: float = 0.1,
) -> Any:
    """Single-objective pymoo minimize (e.g. GA with SBX+PM)."""
    import time

    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize

    from src.optimizers.base import RunResult
    from src.utils.viz.objective_space import (
        DEFAULT_TRAJECTORY_STRIDE,
        build_trajectory,
        nondominated_population_objectives,
    )

    n_var = int(np.asarray(x0).size)
    eval_np = fitness.as_numpy_fn()

    class FlatPINNSOOProblem(Problem):
        def __init__(self) -> None:
            super().__init__(n_var=n_var, n_obj=1, n_ieq_constr=0, xl=xl, xu=xu)

        def _evaluate(self, x, out, *args, **kwargs):
            f = np.zeros((x.shape[0], 1), dtype=float)
            for i in range(x.shape[0]):
                f[i, 0] = float(eval_np(x[i]))
            out["F"] = f

    problem = FlatPINNSOOProblem()
    n_gen = budget.resolved_steps()
    pop_size = budget.population_size

    class AroundX0(FloatRandomSampling):
        def _do(self, problem, n_samples, **kwargs):
            rng = np.random.default_rng(seed)
            X = np.asarray(x0)[None, :] + sigma_init * rng.normal(size=(n_samples, n_var))
            X[0] = np.asarray(x0)
            X = np.clip(X, problem.xl, problem.xu)
            return X

    if hasattr(algorithm, "sampling"):
        algorithm.sampling = AroundX0()

    t0 = time.perf_counter()
    train_cb = _PymooTrainingCallback(budget, fitness=fitness, moo=False)
    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
        save_history=True,
        callback=train_cb,
    )
    wall = time.perf_counter() - t0

    F = np.asarray(res.F, dtype=float).reshape(-1)
    X = np.asarray(res.X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    best_idx = int(np.argmin(F))
    best_theta = X[best_idx]
    best_fitness = float(F[best_idx])

    history = train_cb.history
    fronts_per_step = train_cb.fronts_per_step

    trajectory, step_indices = build_trajectory(fronts_per_step, stride=DEFAULT_TRAJECTORY_STRIDE)
    if res.history:
        final_population = np.asarray(res.history[-1].pop.get("X"), dtype=float)
    else:
        final_population = X
    if final_population.ndim == 1:
        final_population = final_population.reshape(1, -1)
    population_F = nondominated_population_objectives(fitness, final_population)

    n_evals = pop_size * (n_gen + 1)
    return RunResult(
        best_theta=best_theta,
        best_fitness=best_fitness,
        history=history,
        n_evals=n_evals,
        wall_time_s=wall,
        optimizer_name=name,
        mode="soo",
        extras={
            "population_size": pop_size,
            "steps": n_gen,
            "population_F": population_F,
            "objective_trajectory": trajectory,
            "objective_trajectory_steps": step_indices,
        },
    )
