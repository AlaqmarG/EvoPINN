"""jinns second-order / natural-gradient baselines.

``jinns.solve`` runs the whole training in one call and returns only its last weights and
the loss of each step. ``_tracked`` wraps the optimizer so that its state also keeps the
best weights seen, the number of steps made and the line-search trials.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jinns.optimizers._natural_gradient import NGDState

from src.networks.params import flatten_params
from src.optimizers.base import Budget, RunResult
from src.problems.base import ProblemBundle
from src.train.history import emit_history


def _ssbfgs_extra_args():
    """Extra Optax kwargs required by jinns ssBFGS / ssBroyden."""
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


class _Tracking(eqx.Module):
    best_params: Any
    best_loss: jax.Array
    steps: jax.Array
    trials: jax.Array  # line-search trials of all steps


class _TrackedState(eqx.Module):
    tx_state: Any
    tracking: _Tracking


class _TrackedNGDState(NGDState):  # jinns takes the NGD path only for an NGDState
    tracking: _Tracking


def _tracked(tx: Any, loss_name: str) -> optax.GradientTransformationExtraArgs:
    """``tx`` that also records a ``_Tracking``. ``loss_name`` is the keyword in which jinns
    passes the loss at the current weights."""

    def init(params) -> Any:  # an eqx.Module, which optax's OptState does not name
        state = tx.init(params)
        zero = jnp.zeros((), dtype=int)
        tracking = _Tracking(params, jnp.asarray(jnp.inf), zero, zero)
        cls = _TrackedNGDState if isinstance(state, NGDState) else _TrackedState
        # jinns types tx_state as an optax state, which the nested NGD state is not.
        return cls(tx_state=cast(Any, state), tracking=tracking)

    def update(updates, state, params=None, **extra):
        old = state.tracking
        loss = extra[loss_name]
        better = loss < old.best_loss  # NaN is never better
        updates, tx_state = tx.update(updates, state.tx_state, params, **extra)
        found = optax.tree_utils.tree_get_all_with_path(tx_state, "num_linesearch_steps")
        tracking = _Tracking(
            best_params=jax.tree.map(
                lambda new, best: jnp.where(better, new, best), params, old.best_params
            ),
            best_loss=jnp.where(better, loss, old.best_loss),
            steps=old.steps + 1,
            trials=old.trials + sum(n for _, n in found),
        )
        return updates, type(state)(tx_state=tx_state, tracking=tracking)

    return optax.GradientTransformationExtraArgs(init, update)


@dataclass
class SecondOrderOptimizer:
    """Natural gradient (NGD) or ssBFGS via jinns.optimizers.

    Returns the best weights of the run, like the other families, and the last ones in
    ``extras``. ``n_evals`` counts one evaluation per step plus the line-search trials. jinns
    stops a run whose weights become NaN; the history then ends at that step.
    """

    variant: str = "ngd"  # ngd | ssbfgs
    name: str = "ngd"
    learning_rate: float = 1.0  # NGD only: step before the line search (jinns default)
    gram_reg: float = 1e-5  # NGD only: ridge on the Gram matrix (jinns default)
    print_loss_every: int | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        self.name = self.variant

    def _make_optimizer(self):
        import jinns

        if self.variant == "ssbfgs":
            return jinns.optimizers.scale_by_SSBroyden_family(method="SSBFGS")
        return jinns.optimizers.vanilla_ngd(
            sgd_learning_rate=float(self.learning_rate), gram_reg=float(self.gram_reg)
        )

    def minimize_problem(self, problem: ProblemBundle, budget: Budget, key: jax.Array) -> RunResult:
        import jinns

        n_iter = budget.resolved_steps()
        loss_name = "value" if self.variant == "ssbfgs" else "loss_value"
        optimizer = _tracked(self._make_optimizer(), loss_name)
        extra = _ssbfgs_extra_args() if self.variant == "ssbfgs" else None
        t0 = time.perf_counter()
        (
            params,
            total_loss_list,
            loss_by_term,
            data,
            loss,
            opt_state,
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
        tracking = cast("_TrackedState | _TrackedNGDState", opt_state).tracking
        steps, trials = int(tracking.steps), int(tracking.trials)

        # The loss of the last weights is not in jinns's list, so both candidates are scored.
        _, batch = data.get_batch()
        total_loss = jax.jit(lambda p: loss.evaluate(p, batch)[0])
        final_fitness = float(total_loss(params))
        best_fitness = float(total_loss(tracking.best_params))
        final_theta, _ = flatten_params(params.nn_params)
        if best_fitness < final_fitness or not np.isfinite(final_fitness):
            params = tracking.best_params
        else:
            best_fitness = final_fitness
        wall = time.perf_counter() - t0
        problem.params = params
        problem.data = data
        problem.loss = loss

        # jinns leaves zeros after an early stop.
        total_hist = [float(x) for x in np.asarray(total_loss_list)[:steps]]
        history: dict[str, list] = {}
        if loss_by_term is not None:
            # One list per objective of the problem, in its order, then the total.
            for obj in problem.objectives:
                vals = getattr(loss_by_term, obj.term, None)
                if vals is None:
                    continue
                arr = np.asarray(vals)[:steps]
                if arr.ndim > 1:
                    arr = arr.reshape(arr.shape[0], -1).sum(axis=1)
                history[obj.key] = [float(x) for x in arr]
        history["total_loss"] = total_hist

        emit_history(budget, history)

        best_theta, _ = flatten_params(params.nn_params)
        return RunResult(
            best_theta=np.asarray(best_theta),
            best_fitness=best_fitness,
            history=history,
            n_evals=steps + trials,
            wall_time_s=wall,
            optimizer_name=self.name,
            mode="soo",
            extras={
                "params": params,
                "steps": steps,
                "final_theta": np.asarray(final_theta),
                "final_fitness": final_fitness,
            },
        )

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        problem = fitness.problem
        key = jax.random.PRNGKey(problem.config.seed + 19)
        return self.minimize_problem(problem, budget, key)
