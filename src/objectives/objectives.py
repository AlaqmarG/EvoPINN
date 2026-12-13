"""PINN objectives: vector of loss terms or their weighted scalarization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from src.networks.params import flatten_params, replace_nn_params, unflatten_params
from src.problems.base import ProblemBundle


def _scalarize_term(term: Any) -> jnp.ndarray:
    if term is None:
        return jnp.asarray(0.0)
    if isinstance(term, tuple):
        return sum((_scalarize_term(t) for t in term), jnp.asarray(0.0))
    return jnp.asarray(term).astype(jnp.float64).reshape(())


@dataclass
class PINNObjectives:
    """Black-box fitness over flat NN weights.

    Without scalarization weights, ``__call__`` returns the objective vector
    ``(L_pde, L_ic, L_bc, ...)``. With ``weights`` (argument or bound on the
    instance), it returns the weighted sum ``weights @ losses``.
    """

    problem: ProblemBundle
    batch: Any
    unravel: Any
    base_params: Any
    objective_names: tuple[str, ...] = (
        "dyn_loss",
        "initial_condition",
        "boundary_loss",
    )
    weights: jnp.ndarray | None = None

    @classmethod
    def from_problem(
        cls,
        problem: ProblemBundle,
        *,
        freeze_batch: bool = True,
        weights: jnp.ndarray | np.ndarray | None = None,
        key: jax.Array | None = None,
    ) -> PINNObjectives:
        data = problem.data
        if key is not None:
            pass
        data, batch = data.get_batch()
        problem.data = data
        flat, unravel = flatten_params(problem.params.nn_params)
        _ = flat
        bound_weights = None if weights is None else jnp.asarray(weights, dtype=jnp.float64)
        return cls(
            problem=problem,
            batch=batch if freeze_batch else None,
            unravel=unravel,
            base_params=problem.params,
            objective_names=problem.objective_names,
            weights=bound_weights,
        )

    def n_objectives(self) -> int:
        return len(self.objective_names)

    def with_weights(self, weights: jnp.ndarray | np.ndarray) -> PINNObjectives:
        """Return a copy that scalarizes with the given objective weights."""
        return replace(self, weights=jnp.asarray(weights, dtype=jnp.float64))

    def vector_dim(self) -> int:
        flat, _ = flatten_params(self.base_params.nn_params)
        return int(flat.size)

    def initial_vector(self) -> jnp.ndarray:
        flat, _ = flatten_params(self.base_params.nn_params)
        return flat

    def params_from_vector(self, theta: jnp.ndarray) -> Any:
        nn_params = unflatten_params(theta, self.unravel)
        return replace_nn_params(self.base_params, nn_params)

    def loss_vector(self, theta: jnp.ndarray) -> jnp.ndarray:
        params = self.params_from_vector(theta)
        batch = self.batch
        if batch is None:
            self.problem.data, batch = self.problem.data.get_batch()
        _, terms = self.problem.loss.evaluate(params, batch=batch)
        vals = [_scalarize_term(getattr(terms, name, None)) for name in self.objective_names]
        return jnp.stack(vals)

    def __call__(
        self,
        theta: jnp.ndarray,
        weights: jnp.ndarray | np.ndarray | None = None,
    ) -> jnp.ndarray:
        vec = self.loss_vector(theta)
        w = self.weights if weights is None else weights
        if w is None:
            return vec
        w_arr = jnp.asarray(w, dtype=vec.dtype).reshape(-1)
        if int(w_arr.size) != int(vec.size):
            raise ValueError(
                f"weights length {int(w_arr.size)} != n_objectives {int(vec.size)}"
            )
        return jnp.dot(vec, w_arr)

    def evaluate_terms(self, theta: jnp.ndarray) -> dict[str, float]:
        params = self.params_from_vector(theta)
        batch = self.batch
        if batch is None:
            self.problem.data, batch = self.problem.data.get_batch()
        total, terms = self.problem.loss.evaluate(params, batch=batch)
        out = {"total": float(total)}
        for name in self.objective_names:
            out[name] = float(_scalarize_term(getattr(terms, name, None)))
        if self.weights is not None:
            vec = jnp.stack(
                [_scalarize_term(getattr(terms, name, None)) for name in self.objective_names]
            )
            out["weighted_total"] = float(jnp.dot(self.weights, vec))
        return out

    def as_numpy_fn(
        self,
        weights: jnp.ndarray | np.ndarray | None = None,
    ) -> Callable:
        """NumPy wrapper; vector mode if no weights, scalar mode otherwise."""
        w = self.weights if weights is None else weights

        if w is None:

            @jax.jit
            def _vector(theta):
                return self(theta)

            def fn(x: np.ndarray) -> np.ndarray:
                return np.asarray(_vector(jnp.asarray(x)), dtype=float)

            return fn

        w_arr = jnp.asarray(w, dtype=jnp.float64)

        @jax.jit
        def _scalar(theta):
            return self(theta, weights=w_arr)

        def fn(x: np.ndarray) -> float:
            return float(_scalar(jnp.asarray(x)))

        return fn


def _batched(objectives: Any, kind: str) -> Callable:
    """Jit-compiled ``vmap`` of the loss vector (``kind="vector"``) or of the bound
    weighted sum (``kind="scalar"``), built once per objectives instance."""
    cache = objectives.__dict__.setdefault("_batched_cache", {})
    if kind not in cache:
        if kind == "single":
            cache[kind] = jax.jit(objectives.loss_vector)
        else:
            fn = objectives.loss_vector if kind == "vector" else objectives.__call__
            cache[kind] = jax.jit(jax.vmap(fn))
    return cache[kind]


def member_objectives(objectives: Any, theta: Any) -> np.ndarray:
    """``(n_obj,)`` loss vector of one flat weight vector (jit-compiled once)."""
    return np.asarray(_batched(objectives, "single")(jnp.asarray(theta)), dtype=float)


def population_objectives(objectives: Any, population: Any) -> np.ndarray:
    """``(n_pop, n_obj)`` loss vectors of a population of flat weight vectors."""
    return np.asarray(_batched(objectives, "vector")(jnp.asarray(population)), dtype=float)


def population_fitness(objectives: Any, population: Any) -> np.ndarray:
    """``(n_pop,)`` weighted sums (the instance's bound weights) of a population."""
    out = _batched(objectives, "scalar")(jnp.asarray(population))
    return np.asarray(out, dtype=float).reshape(-1)
