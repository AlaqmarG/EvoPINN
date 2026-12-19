"""PINN objectives: vector of loss terms or their weighted scalarization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from src.networks.params import flatten_params, replace_nn_params, unflatten_params
from src.problems.base import Objective, ProblemBundle


def _scalarize_term(term: Any) -> jnp.ndarray:
    if term is None:
        return jnp.asarray(0.0)
    if isinstance(term, tuple):
        return sum((_scalarize_term(t) for t in term), jnp.asarray(0.0))
    return jnp.asarray(term).astype(jnp.float64).reshape(())


@dataclass
class PINNObjectives:
    """Black-box fitness over flat NN weights.

    Without scalarization weights, ``__call__`` returns the objective vector, one loss
    per objective of the problem's class (``problem.objectives``, e.g. ``(L_pde, L_ic,
    L_bc)``). With ``weights`` (argument or bound on the instance), it returns the
    weighted sum ``weights @ losses``.
    """

    problem: ProblemBundle
    batch: Any
    unravel: Any
    base_params: Any
    objectives: tuple[Objective, ...]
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
            objectives=problem.objectives,
            weights=bound_weights,
        )

    @property
    def objective_names(self) -> tuple[str, ...]:
        return tuple(o.key for o in self.objectives)

    def n_objectives(self) -> int:
        return len(self.objectives)

    def _term_values(self, terms: Any) -> list[jnp.ndarray]:
        return [_scalarize_term(getattr(terms, o.term, None)) for o in self.objectives]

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
        return jnp.stack(self._term_values(terms))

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
        vals = self._term_values(terms)
        for name, v in zip(self.objective_names, vals):
            out[name] = float(v)
        if self.weights is not None:
            out["weighted_total"] = float(jnp.dot(self.weights, jnp.stack(vals)))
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

            def vector_fn(x: np.ndarray) -> np.ndarray:
                return np.asarray(_vector(jnp.asarray(x)), dtype=float)

            return vector_fn

        w_arr = jnp.asarray(w, dtype=jnp.float64)

        @jax.jit
        def _scalar(theta):
            return self(theta, weights=w_arr)

        def scalar_fn(x: np.ndarray) -> float:
            return float(_scalar(jnp.asarray(x)))

        return scalar_fn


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
