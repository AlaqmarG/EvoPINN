"""xNES (exponential natural evolution strategy) via evosax (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from evosax.algorithms import xNES

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


class FullMatrixXNES(xNES):
    """evosax xNES with the update of the search matrix ``B`` from the paper.

    evosax 0.3.2 multiplies ``B`` by an elementwise exponential. ``B`` starts diagonal, so
    its other entries stay 0 and only one std per weight is learned. Here ``B`` is updated
    with the matrix exponential (Wierstra et al., 2014). evosax samples
    ``mean + std * z @ B`` with one sample per row, so the exponential goes on the left and
    the mean step is ``std * (fitness @ z) @ B``. The gradient of ``B`` is computed without
    evosax's ``pop x d x d`` array of outer products.
    """

    def _tell(
        self, key: jax.Array, population: Any, fitness: jax.Array, state: Any, params: Any
    ) -> Any:
        z, eye = state.z, jnp.eye(self.num_dims)
        grad_mean = -state.std * (fitness @ z) @ state.B
        updates, opt_state = self.optimizer.update(grad_mean, state.opt_state, state.mean)

        grad_M = (z.T * fitness) @ z - jnp.sum(fitness) * eye
        grad_std = jnp.trace(grad_M) / self.num_dims
        step_B = 0.5 * params.lr_B * (grad_M - grad_std * eye)
        return state.replace(
            mean=optax.apply_updates(state.mean, updates),
            std=state.std * jnp.exp(0.5 * state.lr_std * grad_std),
            opt_state=opt_state,
            B=jax.scipy.linalg.expm(step_B) @ state.B,
        )


@dataclass
class XNESOptimizer:
    """xNES keeps a full ``d x d`` search matrix, so it costs O(pop * d^2 + d^3) per generation.

    - ``sigma_init``: starting step size (sampling std of every weight at generation 0).
      evosax multiplies ``std`` by the matrix ``B = std_init * I``, so ``std_init`` is set
      to ``sqrt(sigma_init)`` here to make the first generation's std equal ``sigma_init``.
    - ``learning_rate_mean``: SGD learning rate on the mean (evosax default 1.0).
    - ``std_lr_scale``: factor on evosax's step-size and matrix learning rates
      (1.0 keeps the evosax defaults).
    """

    name: str = "xnes"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1
    learning_rate_mean: float = 1.0
    std_lr_scale: float = 1.0

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        es = FullMatrixXNES(
            population_size=budget.population_size,
            solution=np.asarray(x0),
            optimizer=optax.sgd(self.learning_rate_mean),
        )
        default = es.default_params
        params = default.replace(
            std_init=np.sqrt(self.sigma_init),
            lr_std_init=default.lr_std_init * self.std_lr_scale,
            lr_B=default.lr_B * self.std_lr_scale,
        )
        return run_distribution_based(
            name=self.name,
            es=es,
            fitness_fn=fitness,
            x0=x0,
            budget=budget,
            seed=self.seed,
            init_low=self.init_low,
            init_high=self.init_high,
            es_params=params,
        )
