"""Gradient-based Adam training via jinns.solve + optax."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from evopinn.nn.params import flatten_params
from evopinn.optimizers.base import Budget, RunResult
from evopinn.problems.base import ProblemBundle
from evopinn.viz.loss_history import emit_history


@dataclass
class AdamOptimizer:
    """Adam (optax) through ``jinns.solve``."""

    name: str = "adam"
    learning_rate: float = 1e-3
    print_loss_every: int | None = None
    verbose: bool = False

    def minimize_problem(self, problem: ProblemBundle, budget: Budget, key: jax.Array) -> RunResult:
        import jinns

        n_iter = budget.resolved_grad_steps()
        optimizer = optax.adam(self.learning_rate)
        t0 = time.perf_counter()
        (
            params,
            total_loss_list,
            loss_by_term,
            data,
            loss,
            *_rest,
        ) = jinns.solve(
            init_params=problem.params,
            data=problem.data,
            optimizer=optimizer,
            loss=problem.loss,
            n_iter=n_iter,
            print_loss_every=self.print_loss_every,
            verbose=self.verbose,
            key=key,
        )
        wall = time.perf_counter() - t0
        problem.params = params
        problem.data = data
        problem.loss = loss

        total_hist = [float(x) for x in np.asarray(total_loss_list)]
        history: dict[str, list] = {"total_loss": total_hist}
        if loss_by_term is not None:
            for term_name in ("dyn_loss", "initial_condition", "boundary_loss"):
                vals = getattr(loss_by_term, term_name, None)
                if vals is None:
                    continue
                arr = np.asarray(vals)
                if arr.ndim > 1:
                    arr = arr.reshape(arr.shape[0], -1).sum(axis=1)
                history[term_name] = [float(x) for x in arr]

        emit_history(budget, history)

        best_theta, _ = flatten_params(params.nn_params)
        best_fit = total_hist[-1] if total_hist else float("nan")
        return RunResult(
            best_theta=np.asarray(best_theta),
            best_fitness=best_fit,
            history=history,
            n_evals=n_iter,
            wall_time_s=wall,
            optimizer_name=self.name,
            mode="soo",
            extras={"params": params},
        )

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        """Prefer ``minimize_problem``; this path reuses a frozen-batch fitness."""
        problem = fitness.problem
        key = jax.random.PRNGKey(problem.config.seed + 17)
        return self.minimize_problem(problem, budget, key)
