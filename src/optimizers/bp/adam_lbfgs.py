"""Adam followed by full-batch L-BFGS (SOO/BP).

Adam runs for ``adam_fraction`` of ``max_steps``; L-BFGS (Optax zoom line search)
then runs for the remaining steps, warm-started from Adam's final weights. Both
phases are ``run_weighted_gd`` runs and their results are joined into one.

Evaluation counting. One step of Adam is one value+gradient evaluation. One step
of L-BFGS is one value+gradient evaluation at the current weights plus one per
line-search trial. The trial count comes from the Optax state (the zoom search
evaluates the loss and gradient once per trial). ``n_evals`` is the true total;
``extras`` holds the breakdown.

Returned weights: the best iterate of both phases, as for the other methods. L-BFGS
itself starts from Adam's last iterate, not its best.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import optax

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp._loop import run_weighted_gd


@dataclass
class AdamLBFGSOptimizer:
    """Adam for ``adam_fraction`` of the steps, then L-BFGS (zoom line search)."""

    name: str = "adam_lbfgs"
    learning_rate: float = 1e-3  # Adam
    adam_fraction: float = 0.5  # share of max_steps spent in Adam
    lbfgs_learning_rate: float = 1.0
    history_size: int = 10
    mode: str = "soo"
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        if self.mode != "soo":
            raise ValueError(f"adam_lbfgs supports mode 'soo' only, got {self.mode!r}")
        if not 0.0 <= float(self.adam_fraction) <= 1.0:
            raise ValueError(f"adam_fraction must be in [0, 1], got {self.adam_fraction}")

        total = int(budget.resolved_steps())
        n_adam = int(round(float(self.adam_fraction) * total))
        n_lbfgs = total - n_adam
        every = budget.resolved_log_every()  # same logging interval in both phases
        t0 = time.perf_counter()

        res_a = None
        theta = np.asarray(x0)
        adam_evals = 0
        adam_done = 0
        if n_adam > 0:
            res_a = run_weighted_gd(
                name=self.name,
                fitness=fitness,
                x0=theta,
                budget=replace(budget, max_steps=n_adam, log_every=every),
                seed=self.seed,
                mode="soo",
                make_transform=lambda: optax.adam(float(self.learning_rate)),
            )
            theta = np.asarray(res_a.extras["final_theta"])
            adam_done = int(res_a.extras["steps"])
            adam_evals = int(res_a.n_evals)

        # A time limit that stopped Adam early also ends the run.
        time_up = budget.max_seconds is not None and (
            time.perf_counter() - t0 >= budget.max_seconds
        )
        res_l = None
        if n_lbfgs > 0 and adam_done == n_adam and not time_up:
            res_l = self._run_lbfgs(fitness, theta, budget, n_lbfgs, every, adam_done, t0)

        if res_a is None and res_l is None:
            raise ValueError("adam_lbfgs needs max_steps >= 1")
        wall = time.perf_counter() - t0
        return self._join(res_a, res_l, adam_evals, wall)

    def _run_lbfgs(
        self,
        fitness: Any,
        theta: np.ndarray,
        budget: Budget,
        n_steps: int,
        every: int,
        adam_steps: int,
        t0: float,
    ) -> RunResult:
        remaining = None
        if budget.max_seconds is not None:
            remaining = max(0.0, budget.max_seconds - (time.perf_counter() - t0))
        return run_weighted_gd(
            name=self.name,
            fitness=fitness,
            x0=theta,
            budget=replace(budget, max_steps=n_steps, log_every=every, max_seconds=remaining),
            seed=self.seed,
            mode="soo",
            make_transform=lambda: optax.lbfgs(
                learning_rate=float(self.lbfgs_learning_rate),
                memory_size=int(self.history_size),
            ),
            uses_linesearch=True,
            count_linesearch=True,
            step_offset=adam_steps,
            eval_offset=adam_steps,  # one evaluation per Adam step
        )

    def _join(
        self,
        res_a: RunResult | None,
        res_l: RunResult | None,
        adam_evals: int,
        wall: float,
    ) -> RunResult:
        history: dict[str, list] = {}
        for res in (res_a, res_l):
            if res is None:
                continue
            for key, values in res.history.items():
                history.setdefault(key, []).extend(values)

        adam_steps = int(res_a.extras["steps"]) if res_a is not None else 0
        lbfgs_steps = int(res_l.extras["steps"]) if res_l is not None else 0
        trials = list(res_l.extras["linesearch_trials"]) if res_l is not None else []
        ls_trials = int(sum(trials))
        lbfgs_evals = lbfgs_steps + ls_trials  # one at each iterate plus the trials

        # Better of the best Adam iterate and the best L-BFGS iterate.
        chosen, source = res_a, "adam"
        if res_l is not None:
            f_l = float(res_l.best_fitness)
            if res_a is None or (np.isfinite(f_l) and f_l <= float(res_a.best_fitness)):
                chosen, source = res_l, "lbfgs"
        if chosen is None:
            raise ValueError("neither the Adam nor the L-BFGS phase ran")
        last = res_l if res_l is not None else chosen
        return RunResult(
            best_theta=np.asarray(chosen.best_theta),
            best_fitness=np.asarray(chosen.best_fitness),
            history=history,
            n_evals=adam_evals + lbfgs_evals,
            wall_time_s=wall,
            optimizer_name=self.name,
            mode="soo",
            extras={
                "best_objectives": chosen.extras["best_objectives"],
                "final_theta": last.extras["final_theta"],
                "final_fitness": last.extras["final_fitness"],
                "steps": adam_steps + lbfgs_steps,
                "adam_steps": adam_steps,
                "lbfgs_steps": lbfgs_steps,
                "adam_evals": adam_evals,
                "lbfgs_evals": lbfgs_evals,
                "lbfgs_linesearch_evals": ls_trials,
                "lbfgs_linesearch_trials_per_step": trials,
                "returned": source,
            },
        )
