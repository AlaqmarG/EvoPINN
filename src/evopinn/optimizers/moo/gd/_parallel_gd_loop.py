"""Parallel weighted-sum GD for MOO: N independent scalarized trainers."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from pina.solver import PhysicsInformedSingleModelSolver

from evopinn.metrics.pareto import mo_front_metrics, nondominated_front, pick_min_total
from evopinn.nn.params import flatten_params, load_vector
from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.moo.gd.weights import sample_scalar_weights
from evopinn.optimizers.soo.gd._torch_loop import _weighted_total
from evopinn.viz.loss_history import empty_loss_history, emit_training_step
from evopinn.viz.objective_space import DEFAULT_TRAJECTORY_STRIDE, build_trajectory


@dataclass
class _GDMember:
    model: Any
    solver: PhysicsInformedSingleModelSolver
    optimizer: torch.optim.Optimizer
    scalar_weights: np.ndarray


def run_parallel_weighted_gd(
    *,
    name: str,
    fitness: Any,
    x0: np.ndarray,
    budget: Budget,
    optimizer_factory: Callable[[list[torch.nn.Parameter]], torch.optim.Optimizer],
    seed: int = 0,
    lbfgs: bool = False,
) -> RunResult:
    """Train ``population_size`` PINNs in parallel, each with its own scalar weights."""
    problem = fitness.problem
    n_members = int(budget.population_size)
    n_steps = budget.resolved_steps()
    n_obj = fitness.n_objectives()
    scalar_weights = sample_scalar_weights(n_members, n_obj, seed)
    x0 = np.asarray(x0, dtype=np.float64)

    members: list[_GDMember] = []
    for i in range(n_members):
        model = copy.deepcopy(problem.model)
        load_vector(model, x0)
        solver = PhysicsInformedSingleModelSolver(problem.pina_problem, model)
        optimizer = optimizer_factory(list(model.parameters()))
        members.append(_GDMember(model, solver, optimizer, scalar_weights[i]))

    history = empty_loss_history()
    fronts_per_step: list[np.ndarray] = []
    t0 = time.perf_counter()

    for _ in range(n_steps):
        objectives = np.zeros((n_members, n_obj), dtype=np.float64)
        for j, member in enumerate(members):
            if lbfgs:

                def closure(m=member):
                    m.optimizer.zero_grad()
                    total, terms = _weighted_total(
                        m.solver,
                        problem.pina_problem,
                        problem.batches,
                        problem.condition_map,
                        weights=m.scalar_weights,
                    )
                    total.backward()
                    return total

                member.optimizer.step(closure)
                _, terms = _weighted_total(
                    member.solver,
                    problem.pina_problem,
                    problem.batches,
                    problem.condition_map,
                    weights=None,
                )
            else:
                member.optimizer.zero_grad()
                total, terms = _weighted_total(
                    member.solver,
                    problem.pina_problem,
                    problem.batches,
                    problem.condition_map,
                    weights=member.scalar_weights,
                )
                total.backward()
                member.optimizer.step()
            objectives[j] = [
                float(terms["dyn_loss"]),
                float(terms["initial_condition"]),
                float(terms["boundary_loss"]),
            ]

        front = nondominated_front(objectives)
        fronts_per_step.append(front)
        best_idx = int(pick_min_total(objectives))
        history["dyn_loss"].append(float(objectives[best_idx, 0]))
        history["initial_condition"].append(float(objectives[best_idx, 1]))
        history["boundary_loss"].append(float(objectives[best_idx, 2]))
        history["total_loss"].append(float(objectives[best_idx].sum()))

        mo_extra: dict[str, float] | None = None
        random_ref = getattr(budget, "mo_random_reference", None)
        if random_ref is not None and front.size:
            mo_extra = mo_front_metrics(front, random_ref)
        emit_training_step(budget, history, extra_metrics=mo_extra)

    thetas = np.stack([flatten_params(m.model)[0] for m in members], axis=0)
    if n_steps > 0:
        F = objectives
    else:
        F = np.stack([fitness.loss_vector(thetas[i]) for i in range(n_members)], axis=0)

    pareto_F = nondominated_front(F)
    pareto_rows: list[np.ndarray] = []
    for p in pareto_F:
        matches = np.where(np.all(np.isclose(F, p, rtol=1e-9, atol=1e-12), axis=1))[0]
        pareto_rows.append(thetas[int(matches[0])])
    pareto_X = np.stack(pareto_rows, axis=0) if pareto_rows else thetas[:0]

    best_idx = int(pick_min_total(pareto_F))
    best_theta = pareto_X[best_idx]
    best_fitness = pareto_F[best_idx]

    trajectory, step_indices = build_trajectory(fronts_per_step, stride=DEFAULT_TRAJECTORY_STRIDE)
    wall = time.perf_counter() - t0

    return RunResult(
        best_theta=np.asarray(best_theta),
        best_fitness=np.asarray(best_fitness),
        history=history,
        n_evals=int(n_members * max(n_steps, 1)),
        wall_time_s=wall,
        optimizer_name=name,
        mode="moo",
        extras={
            "pareto_X": np.asarray(pareto_X),
            "pareto_F": np.asarray(pareto_F),
            "population_F": np.asarray(pareto_F),
            "population_size": n_members,
            "steps": n_steps,
            "scalar_weights": scalar_weights,
            "objective_trajectory": trajectory,
            "objective_trajectory_steps": step_indices,
        },
    )
