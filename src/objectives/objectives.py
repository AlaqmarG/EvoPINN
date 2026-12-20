"""PINN objectives: vector of loss terms or their weighted scalarization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.networks.params import flatten_params, replace_nn_params, unflatten_params
from src.problems.base import Objective, ProblemBundle
from src.sampling import Sampling


def _scalarize_term(term: Any) -> jnp.ndarray:
    if term is None:
        return jnp.asarray(0.0)
    if isinstance(term, tuple):
        return sum((_scalarize_term(t) for t in term), jnp.asarray(0.0))
    return jnp.asarray(term).astype(float).reshape(())


@dataclass
class PINNObjectives:
    """Black-box fitness over flat NN weights.

    Without scalarization weights, ``__call__`` returns the objective vector, one loss
    per objective of the problem's class (``problem.objectives``, e.g. ``(L_pde, L_ic,
    L_bc)``). With ``weights`` (argument or bound on the instance), it returns the
    weighted sum ``weights @ losses``.

    The losses are taken on ``batch``, the training points. With a ``sampling`` that
    changes the points (from ``problem.config.sampling``) a distribution ES replaces the
    interior points as it goes (``with_domain``) and puts them back at the end.
    """

    problem: ProblemBundle
    batch: Any
    unravel: Any
    base_params: Any
    objectives: tuple[Objective, ...]
    weights: jnp.ndarray | None = None
    sampling: Sampling | None = None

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
        bound_weights = None if weights is None else jnp.asarray(weights, dtype=float)
        return cls(
            problem=problem,
            batch=batch if freeze_batch else None,
            unravel=unravel,
            base_params=problem.params,
            objectives=problem.objectives,
            weights=bound_weights,
            sampling=problem.config.sampling,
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
        return replace(self, weights=jnp.asarray(weights, dtype=float))

    def vector_dim(self) -> int:
        flat, _ = flatten_params(self.base_params.nn_params)
        return int(flat.size)

    def initial_vector(self) -> jnp.ndarray:
        flat, _ = flatten_params(self.base_params.nn_params)
        return flat

    def params_from_vector(self, theta: jnp.ndarray) -> Any:
        nn_params = unflatten_params(theta, self.unravel)
        return replace_nn_params(self.base_params, nn_params)

    def loss_vector(self, theta: jnp.ndarray, batch: Any = None) -> jnp.ndarray:
        """Losses of ``theta`` on ``batch``, by default the instance's own batch."""
        params = self.params_from_vector(theta)
        if batch is None:
            batch = self.batch
        if batch is None:
            self.problem.data, batch = self.problem.data.get_batch()
        _, terms = self.problem.loss.evaluate(params, batch=batch)
        return jnp.stack(self._term_values(terms))

    def __call__(
        self,
        theta: jnp.ndarray,
        weights: jnp.ndarray | np.ndarray | None = None,
        batch: Any = None,
    ) -> jnp.ndarray:
        vec = self.loss_vector(theta, batch)
        w = self.weights if weights is None else weights
        if w is None:
            return vec
        w_arr = jnp.asarray(w, dtype=vec.dtype).reshape(-1)
        if int(w_arr.size) != int(vec.size):
            raise ValueError(
                f"weights length {int(w_arr.size)} != n_objectives {int(vec.size)}"
            )
        return jnp.dot(vec, w_arr)

    def with_domain(self, points: Any) -> Any:
        """The training batch with ``points`` (as many) as its interior points.

        Its initial, boundary and terminal points are kept.
        """
        if self.batch is None:
            raise ValueError("new interior points need a fixed training batch")
        old = self.batch.domain_batch
        new = jnp.asarray(points, dtype=old.dtype)
        if new.shape != old.shape:
            raise ValueError(f"{new.shape} interior points, expected {old.shape}")
        return eqx.tree_at(lambda b: b.domain_batch, self.batch, new)

    def residuals(self, theta: jnp.ndarray, points: Any) -> jnp.ndarray:
        """|N[u](x)| of ``theta`` at each of ``points``: the PDE loss is the mean of its
        square over the interior points."""
        params = self.params_from_vector(theta)
        loss = self.problem.loss
        dyn = loss.dynamic_loss if isinstance(loss.dynamic_loss, tuple) else (loss.dynamic_loss,)
        x = jnp.asarray(points)
        r = jnp.concatenate(
            [jax.vmap(lambda z, d=d: jnp.atleast_1d(d.evaluate(z, loss.u, params)))(x) for d in dyn],
            axis=-1,
        )
        return jnp.sqrt(jnp.sum(r**2, axis=-1))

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

        w_arr = jnp.asarray(w, dtype=float)

        @jax.jit
        def _scalar(theta):
            return self(theta, weights=w_arr)

        def scalar_fn(x: np.ndarray) -> float:
            return float(_scalar(jnp.asarray(x)))

        return scalar_fn


def _batched(objectives: Any, kind: str) -> Callable:
    """Jit-compiled loss vector of one member (``kind="single"``), or ``vmap`` of the
    loss vector (``"vector"``) or of the bound weighted sum (``"scalar"``) over a
    population. Built once per objectives instance. The batch is an argument, so a
    batch the instance gets later is used without compiling again."""
    cache = objectives.__dict__.setdefault("_batched_cache", {})
    if kind not in cache:
        if kind == "single":
            cache[kind] = jax.jit(lambda th, b: objectives.loss_vector(th, b))
        else:
            fn = objectives.loss_vector if kind == "vector" else objectives.__call__
            cache[kind] = jax.jit(
                jax.vmap(lambda th, b: fn(th, batch=b), in_axes=(0, None))
            )
    return cache[kind]


def _run(objectives: Any, kind: str, x: Any) -> np.ndarray:
    out = _batched(objectives, kind)(jnp.asarray(x), getattr(objectives, "batch", None))
    return np.asarray(out, dtype=float)


def member_objectives(objectives: Any, theta: Any) -> np.ndarray:
    """``(n_obj,)`` loss vector of one flat weight vector on the current batch."""
    return _run(objectives, "single", theta)


def population_objectives(objectives: Any, population: Any) -> np.ndarray:
    """``(n_pop, n_obj)`` loss vectors of a population on the current batch."""
    return _run(objectives, "vector", population)


def population_fitness(objectives: Any, population: Any) -> np.ndarray:
    """``(n_pop,)`` weighted sums (the instance's bound weights) on the current batch."""
    return _run(objectives, "scalar", population).reshape(-1)
