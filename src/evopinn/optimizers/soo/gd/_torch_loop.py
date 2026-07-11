"""PyTorch gradient-descent training loop for PINA PINNs."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch

from evopinn.nn.params import flatten_params
from evopinn.optimizers.base import Budget, RunResult
from evopinn.problems.base import ProblemBundle
from evopinn.viz.loss_history import emit_history


def _weighted_total(
    solver: Any,
    pina_problem: Any,
    batches: dict[str, dict[str, Any]],
    condition_map: dict[str, str],
    weights: np.ndarray | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    solver.train()
    terms: dict[str, float] = {}
    losses: list[torch.Tensor] = []
    for cond_name, obj_name in condition_map.items():
        cond = pina_problem.conditions[cond_name]
        data = {"input": batches[cond_name]["input"]}
        loss = solver._compute_condition_loss(cond, data, 0)
        terms[obj_name] = float(loss.detach().cpu())
        losses.append(loss)
    total = sum(losses)
    if weights is not None:
        w = torch.as_tensor(np.asarray(weights, dtype=np.float64), dtype=total.dtype)
        stacked = torch.stack(losses)
        total = (stacked * w).sum()
    terms["total"] = float(total.detach().cpu())
    return total, terms


def run_torch_gd(
    *,
    name: str,
    problem: ProblemBundle,
    budget: Budget,
    optimizer_factory: Callable[[list[torch.nn.Parameter]], torch.optim.Optimizer],
    weights: np.ndarray | None = None,
    lbfgs: bool = False,
) -> RunResult:
    """Full-batch GD with PyTorch optimizers."""
    n_iter = budget.resolved_grad_steps()
    model = problem.model
    solver = problem.solver
    params = list(model.parameters())
    optimizer = optimizer_factory(params)

    history: dict[str, list] = {
        "dyn_loss": [],
        "initial_condition": [],
        "boundary_loss": [],
        "total_loss": [],
    }
    t0 = time.perf_counter()

    if lbfgs:

        def closure():
            optimizer.zero_grad()
            total, terms = _weighted_total(
                solver,
                problem.pina_problem,
                problem.batches,
                problem.condition_map,
                weights=weights,
            )
            total.backward()
            for key in ("dyn_loss", "initial_condition", "boundary_loss"):
                history[key].append(float(terms[key]))
            history["total_loss"].append(float(terms["total"]))
            return total

        for _ in range(n_iter):
            optimizer.step(closure)
    else:
        for _ in range(n_iter):
            optimizer.zero_grad()
            total, terms = _weighted_total(
                solver,
                problem.pina_problem,
                problem.batches,
                problem.condition_map,
                weights=weights,
            )
            total.backward()
            optimizer.step()
            for key in ("dyn_loss", "initial_condition", "boundary_loss"):
                history[key].append(float(terms[key]))
            history["total_loss"].append(float(terms["total"]))

    wall = time.perf_counter() - t0

    emit_history(budget, history)

    best_theta, _ = flatten_params(model)
    best_fit = history["total_loss"][-1] if history["total_loss"] else float("nan")
    return RunResult(
        best_theta=np.asarray(best_theta),
        best_fitness=best_fit,
        history=history,
        n_evals=n_iter,
        wall_time_s=wall,
        optimizer_name=name,
        mode="soo",
        extras={"params": model},
    )
