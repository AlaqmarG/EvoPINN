"""jinns second-order / natural-gradient baselines."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from evopinn.nn.params import flatten_params
from evopinn.optimizers.base import Budget, RunResult
from evopinn.problems.base import ProblemBundle
from evopinn.viz.loss_history import emit_history


def _ssbfgs_extra_args():
    """Extra Optax kwargs required by jinns ssBFGS / ssBroyden."""
    import jinns
    from jinns.solver._utils import GetJinnsVariableName

    def callback_value_fn(params, batch, loss):
        return loss.evaluate(params, batch)[0]

    def callback_grad_fn(params, batch, loss):
        return jax.grad(lambda p: loss.evaluate(p, batch)[0])(params)

    return {
        "value": GetJinnsVariableName("train_loss_value"),
        "grad_pt": GetJinnsVariableName("grads"),
        "value_fn": callback_value_fn,
        "grad_fn": callback_grad_fn,
        "batch": GetJinnsVariableName("batch"),
        "loss": GetJinnsVariableName("loss"),
    }


@dataclass
class SecondOrderOptimizer:
    """Natural gradient (NGD) or ssBFGS via jinns.optimizers."""

    variant: str = "ngd"  # ngd | ssbfgs
    name: str = "ngd"
    print_loss_every: int | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        self.name = self.variant

    def _make_optimizer(self):
        import jinns

        if self.variant == "ssbfgs":
            return jinns.optimizers.self_scaled_bfgs_or_broyden(broyden=False)
        return jinns.optimizers.vanilla_ngd()

    def minimize_problem(self, problem: ProblemBundle, budget: Budget, key: jax.Array) -> RunResult:
        import jinns

        n_iter = budget.resolved_grad_steps()
        optimizer = self._make_optimizer()
        extra = _ssbfgs_extra_args() if self.variant == "ssbfgs" else None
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
            extra_optax_args_and_kwargs=extra,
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
        return RunResult(
            best_theta=np.asarray(best_theta),
            best_fitness=total_hist[-1] if total_hist else float("nan"),
            history=history,
            n_evals=n_iter,
            wall_time_s=wall,
            optimizer_name=self.name,
            mode="soo",
            extras={"params": params},
        )

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        problem = fitness.problem
        key = jax.random.PRNGKey(problem.config.seed + 19)
        return self.minimize_problem(problem, budget, key)
