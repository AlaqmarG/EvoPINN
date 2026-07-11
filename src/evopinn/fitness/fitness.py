"""Unified PINN fitness: vector losses or weighted scalarization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from evopinn.nn.params import flatten_params, load_vector, replace_nn_params
from evopinn.problems.base import ProblemBundle
from evopinn.problems.pina_common import evaluate_terms


@dataclass
class PINNFitness:
    """Black-box fitness over flat NN weights.

    Without scalarization weights, ``__call__`` returns the objective vector
    ``(L_pde, L_ic, L_bc, ...)``. With ``weights`` (argument or bound on the
    instance), it returns the weighted sum ``weights @ losses``.
    """

    problem: ProblemBundle
    unravel: Any
    base_params: Any
    objective_names: tuple[str, ...] = (
        "dyn_loss",
        "initial_condition",
        "boundary_loss",
    )
    weights: np.ndarray | None = None

    @classmethod
    def from_problem(
        cls,
        problem: ProblemBundle,
        *,
        freeze_batch: bool = True,
        weights: np.ndarray | None = None,
        seed: int | None = None,
    ) -> PINNFitness:
        _ = freeze_batch, seed
        flat, unravel = flatten_params(problem.model)
        _ = flat
        bound_weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        return cls(
            problem=problem,
            unravel=unravel,
            base_params=problem.model,
            objective_names=problem.objective_names,
            weights=bound_weights,
        )

    def n_objectives(self) -> int:
        return len(self.objective_names)

    def with_weights(self, weights: np.ndarray) -> PINNFitness:
        """Return a copy that scalarizes with the given objective weights."""
        return replace(self, weights=np.asarray(weights, dtype=np.float64))

    def vector_dim(self) -> int:
        flat, _ = flatten_params(self.base_params)
        return int(flat.size)

    def initial_vector(self) -> np.ndarray:
        flat, _ = flatten_params(self.base_params)
        return flat

    def params_from_vector(self, theta: np.ndarray) -> Any:
        model = replace_nn_params(self.base_params, self.base_params)
        load_vector(model, np.asarray(theta, dtype=np.float64))
        self.problem.model = model
        self.problem.solver.model = model
        return model

    def loss_vector(self, theta: np.ndarray) -> np.ndarray:
        self.params_from_vector(theta)
        terms = evaluate_terms(
            self.problem.solver,
            self.problem.pina_problem,
            self.problem.batches,
            self.problem.condition_map,
        )
        vals = [float(terms[name]) for name in self.objective_names]
        return np.asarray(vals, dtype=np.float64)

    def __call__(
        self,
        theta: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        vec = self.loss_vector(theta)
        w = self.weights if weights is None else weights
        if w is None:
            return vec
        w_arr = np.asarray(w, dtype=vec.dtype).reshape(-1)
        if int(w_arr.size) != int(vec.size):
            raise ValueError(
                f"weights length {int(w_arr.size)} != n_objectives {int(vec.size)}"
            )
        return np.dot(vec, w_arr)

    def evaluate_terms(self, theta: np.ndarray) -> dict[str, float]:
        self.params_from_vector(theta)
        return evaluate_terms(
            self.problem.solver,
            self.problem.pina_problem,
            self.problem.batches,
            self.problem.condition_map,
        )

    def as_numpy_fn(
        self,
        weights: np.ndarray | None = None,
    ) -> Callable:
        """NumPy wrapper; vector mode if no weights, scalar mode otherwise."""
        w = self.weights if weights is None else weights

        if w is None:

            def fn(x: np.ndarray) -> np.ndarray:
                return np.asarray(self(x), dtype=float)

            return fn

        w_arr = np.asarray(w, dtype=np.float64)

        def fn(x: np.ndarray) -> float:
            return float(self(x, weights=w_arr))

        return fn
