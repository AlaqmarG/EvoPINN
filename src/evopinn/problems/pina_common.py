"""Shared PINA problem setup and loss evaluation."""

from __future__ import annotations

from typing import Any

import torch
from pina.model import FeedForward
from pina.solver import PhysicsInformedSingleModelSolver

from evopinn.nn.mlp import create_feedforward
from evopinn.problems.base import ProblemConfig

OBJECTIVE_ORDER = ("dyn_loss", "initial_condition", "boundary_loss")

BURGERS_CONDITION_MAP = {
    "D": "dyn_loss",
    "t0": "initial_condition",
    "boundary": "boundary_loss",
}

ALLEN_CAHN_CONDITION_MAP = {
    "D": "dyn_loss",
    "t0": "initial_condition",
    "boundary": "boundary_loss",
}


def _freeze_batches(pina_problem: Any) -> dict[str, dict[str, Any]]:
    batches: dict[str, dict[str, Any]] = {}
    for cond_name in pina_problem.conditions:
        batches[cond_name] = {"input": pina_problem.conditions[cond_name].data.data["input"]}
    return batches


def discretise_problem(
    pina_problem: Any,
    config: ProblemConfig,
    *,
    has_boundary: bool,
) -> None:
    """Sample collocation points per domain (jinns-compatible batch sizes)."""
    pina_problem.discretise_domain(
        n=int(config.n_domain),
        mode="random",
        domains=["D"],
    )
    if has_boundary:
        pina_problem.discretise_domain(
            n=int(config.n_boundary),
            mode="random",
            domains=["boundary"],
        )
    pina_problem.discretise_domain(
        n=int(config.n_initial),
        mode="random",
        domains=["t0"],
    )
    pina_problem.move_discretisation_into_conditions()


def build_pina_stack(
    pina_problem: Any,
    config: ProblemConfig,
    *,
    has_boundary: bool,
    condition_map: dict[str, str],
) -> tuple[FeedForward, PhysicsInformedSingleModelSolver, dict[str, dict[str, Any]]]:
    """Create model, solver, and frozen condition batches."""
    torch.manual_seed(int(config.seed))
    model = create_feedforward(
        input_dimensions=len(pina_problem.input_variables),
        width=int(config.width),
        depth=int(config.depth),
    )
    discretise_problem(pina_problem, config, has_boundary=has_boundary)
    solver = PhysicsInformedSingleModelSolver(pina_problem, model)
    batches = _freeze_batches(pina_problem)
    return model, solver, batches


def evaluate_terms(
    solver: PhysicsInformedSingleModelSolver,
    pina_problem: Any,
    batches: dict[str, dict[str, Any]],
    condition_map: dict[str, str],
) -> dict[str, float]:
    """Evaluate per-objective PINA condition losses."""
    solver.train()
    terms: dict[str, float] = {}
    total = 0.0
    for cond_name, obj_name in condition_map.items():
        cond = pina_problem.conditions[cond_name]
        data = {"input": batches[cond_name]["input"]}
        loss = solver._compute_condition_loss(cond, data, 0)
        val = float(loss.detach().cpu())
        terms[obj_name] = val
        total += val
    terms["total"] = total
    return terms


def predict_field(model: FeedForward, t_x: Any) -> torch.Tensor:
    """Evaluate ``u(t,x)`` from a ``(N,2)`` array with columns ``[t,x]``."""
    import numpy as np
    from pina._src.core.label_tensor import LabelTensor

    arr = np.asarray(t_x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    param_dtype = next(model.parameters()).dtype
    tensor = torch.as_tensor(arr, dtype=param_dtype)
    labels = ["t", "x"] if arr.shape[1] == 2 else list(model.input_variables)
    inputs = LabelTensor(tensor, labels=labels)
    model.eval()
    with torch.no_grad():
        out = model(inputs)
    return out
