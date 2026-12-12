"""Experiment runner: config → problem → optimizer → metrics/artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from src.metrics.front_history import front_recorder_from_config
from src.metrics.knee_solution import evaluate_knee_solution
from src.metrics.pareto import (
    mo_front_metrics,
    nadir_point,
    pick_min_total,
    sample_random_network_objectives,
)
from src.metrics.residual import residual_on_grid
from src.metrics.solution_error import relative_l2_error
from src.networks.params import replace_nn_params, unflatten_params
from src.objectives import PINNObjectives
from src.optimizers import create_optimizer, is_moo
from src.optimizers.base import Budget, RunResult
from src.optimizers.taxonomy import objective_type, paradigm, taxonomy_label
from src.problems.base import ProblemConfig, build_problem
from src.train.logging_utils import (
    ExperimentLogger,
    wandb_config_from_dict,
    wandb_final_metrics,
)
from src.utils.paths import resolve_log_dir, resolve_run_dir
from src.utils.viz.loss_curves import plot_loss_curves
from src.utils.viz.objective_space import (
    DEFAULT_TRAJECTORY_STRIDE,
    build_trajectory,
    objectives_from_loss_history,
)
from src.utils.viz.pareto_front import plot_objective_trajectory, plot_pareto_front
from src.utils.viz.plot_titles import experiment_plot_title
from src.utils.viz.solution import plot_solution_field


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cli_run(argv: list[str] | None = None) -> int:
    """Entry point used by ``scripts/run.py``."""
    import argparse

    parser = argparse.ArgumentParser(description="Run an EvoPINN training experiment")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=None, help="online|offline|disabled")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    args = parser.parse_args(argv)
    metrics = run_experiment(
        args.config,
        optimizer_name=args.optimizer,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        wandb_mode=args.wandb_mode,
        seed_override=args.seed,
    )
    print(json.dumps(metrics, indent=2))
    return 0


def problem_config_from_dict(cfg: dict[str, Any]) -> ProblemConfig:
    p = cfg.get("problem", {})
    return ProblemConfig(
        seed=int(cfg.get("seed", p.get("seed", 0))),
        width=int(p.get("width", 32)),
        depth=int(p.get("depth", 3)),
        n_domain=int(p.get("n_domain", 256)),
        n_boundary=int(p.get("n_boundary", 128)),
        n_initial=int(p.get("n_initial", 128)),
        domain_batch_size=p.get("domain_batch_size"),
        border_batch_size=p.get("border_batch_size"),
        initial_batch_size=p.get("initial_batch_size"),
        tmax=float(p.get("tmax", 1.0)),
        extra=dict(p.get("extra", {})),
    )


def budget_from_dict(cfg: dict[str, Any]) -> Budget:
    b = cfg.get("budget", {})
    return Budget(
        max_evals=b.get("max_evals"),
        max_steps=b.get("max_steps", b.get("max_generations")),
        max_seconds=b.get("max_seconds"),
        population_size=int(b.get("population_size", 64)),
        n_steps=b.get("n_steps", b.get("n_iter")),
    )


def _apply_theta(problem, fitness: PINNObjectives, theta: np.ndarray):
    nn = unflatten_params(jnp.asarray(theta), fitness.unravel)
    params = replace_nn_params(fitness.base_params, nn)
    problem.params = params
    return params


def _default_group(problem_name: str, optimizer_name: str) -> str:
    return f"{problem_name}_{optimizer_name}"


def _default_run_name(problem_name: str, opt_name: str, seed: int) -> str:
    return f"{problem_name}_{opt_name}_seed{seed}"


def _plot_objective_space_artifacts(
    *,
    run_dir: Path,
    problem_name: str,
    opt_name: str,
    result: RunResult,
    highlight_idx: int | None = None,
) -> None:
    """Write combined Pareto / objective-space figures when data is available.

    Figures only: ``pareto_F.npy`` is saved by the runner (the final solution(s)).
    """
    trajectory = result.extras.get("objective_trajectory") or []
    step_indices = result.extras.get("objective_trajectory_steps") or []

    def _title(suffix: str) -> str:
        return experiment_plot_title(problem_name, opt_name, suffix)

    if "pareto_F" in result.extras:
        F = np.asarray(result.extras["pareto_F"])
        plot_pareto_front(
            F,
            run_dir / "pareto.png",
            highlight_idx=highlight_idx,
            title=_title("Pareto front"),
        )
        if trajectory:
            plot_objective_trajectory(
                trajectory,
                run_dir / "pareto_trajectory.png",
                step_indices=step_indices,
                highlight_idx=highlight_idx,
                final_front=F,
                title=_title("Pareto trajectory"),
            )
        return

    if "population_F" in result.extras:
        F = np.asarray(result.extras["population_F"])
        hi = highlight_idx
        if hi is None and F.shape[0] > 0:
            hi = pick_min_total(F)
        plot_pareto_front(
            F,
            run_dir / "pareto.png",
            highlight_idx=hi,
            title=_title("Population front"),
        )
        if trajectory:
            plot_objective_trajectory(
                trajectory,
                run_dir / "pareto_trajectory.png",
                step_indices=step_indices,
                highlight_idx=hi,
                final_front=F,
                title=_title("Population trajectory"),
            )
        return

    F_hist = objectives_from_loss_history(result.history)
    if F_hist.size == 0:
        return
    point_trajectory = [F_hist[i : i + 1] for i in range(F_hist.shape[0])]
    traj, steps = build_trajectory(point_trajectory, stride=DEFAULT_TRAJECTORY_STRIDE)
    plot_pareto_front(
        F_hist[-1:],
        run_dir / "pareto.png",
        highlight_idx=0,
        title=_title("Objective point"),
    )
    plot_objective_trajectory(
        traj,
        run_dir / "pareto_trajectory.png",
        step_indices=steps,
        highlight_idx=0,
        final_front=F_hist[-1:],
        title=_title("Objective trajectory"),
    )


def run_experiment(
    config: dict[str, Any] | str | Path,
    *,
    optimizer_name: str | None = None,
    output_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    wandb_mode: str | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Run one training experiment and write artifacts + logs."""
    config_path = None if isinstance(config, dict) else str(config)
    if not isinstance(config, dict):
        config = load_config(config)

    jax.config.update("jax_enable_x64", True)

    seed = int(seed_override if seed_override is not None else config.get("seed", 0))
    config = {**config, "seed": seed}

    problem_name = config["problem"]["name"]
    cfg_opt = config.get("optimizer", {}) or {}
    opt_name = (optimizer_name or cfg_opt.get("name", "adam")).lower()
    if optimizer_name is not None and optimizer_name.lower() != str(cfg_opt.get("name", "")).lower():
        opt_kwargs: dict[str, Any] = {"seed": seed}
    else:
        opt_kwargs = dict(cfg_opt.get("kwargs", {}))
        opt_kwargs.setdefault("seed", seed)

    mode = "moo" if (is_moo(opt_name, mode=config.get("mode")) or config.get("mode") == "moo") else str(config.get("mode", "soo"))
    run_name = config.get("run_name") or _default_run_name(problem_name, opt_name, seed)
    group = config.get("group") or _default_group(problem_name, opt_name)

    out = Path(output_dir or config.get("output_dir", "results"))
    run_dir = resolve_run_dir(out, config, config_path=config_path, run_name=run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_subdir = str(run_dir.relative_to(out).as_posix())

    logs_root = Path(log_dir or config.get("log_dir", "logs"))
    log_run_dir = resolve_log_dir(logs_root, config, config_path=config_path, run_name=run_name)
    log_run_dir.mkdir(parents=True, exist_ok=True)
    log_subdir = str(log_run_dir.relative_to(logs_root).as_posix())
    wandb_defaults = {
        "enabled": True,
        "project": "EvoPINN",
        "entity": "rasa_research",
        "group": group,
        "name": run_name,
        "mode": wandb_mode or "online",
        "tags": [problem_name, opt_name, mode],
    }
    if wandb_mode is not None:
        wandb_defaults["mode"] = wandb_mode
    wcfg = wandb_config_from_dict(
        config,
        defaults=wandb_defaults,
        problem_name=problem_name,
        optimizer_name=opt_name,
        run_name=run_name,
    )
    wcfg.group = wcfg.group or group
    group = wcfg.group
    if wandb_mode is not None:
        wcfg.mode = wandb_mode
        if wandb_mode == "disabled":
            wcfg.enabled = False

    resolved_config = {
        **config,
        # Record the W&B mode actually used (a --wandb-mode override wins).
        "wandb": {**(config.get("wandb") or {}), "mode": wcfg.mode, "enabled": wcfg.enabled},
        "optimizer_resolved": opt_name,
        "run_name": run_name,
        "group": group,
        "result_subdir": result_subdir,
        "log_subdir": log_subdir,
        "config_path": config_path,
    }
    elog = ExperimentLogger(
        run_name=run_name,
        log_dir=log_run_dir,
        wandb_cfg=wcfg,
        config=resolved_config,
    )
    elog.info("Starting run %s (group=%s, seed=%s)", run_name, group, seed)
    elog.info("Log file: %s", elog.log_path)
    elog.info("Problem=%s optimizer=%s mode=%s", problem_name, opt_name, mode)

    try:
        pcfg = problem_config_from_dict(config)
        budget = budget_from_dict(config)
        key = jax.random.PRNGKey(seed)
        problem = build_problem(problem_name, pcfg, key)
        elog.info("Built problem; collocation n=%s", pcfg.n_domain)

        fitness = PINNObjectives.from_problem(problem, freeze_batch=True)
        moo = is_moo(opt_name, mode=mode) or mode == "moo"
        if moo:
            eval_fitness: Any = fitness
        else:
            eval_fitness = fitness.with_weights(jnp.ones(fitness.n_objectives()))

        key, ref_key = jax.random.split(key)
        random_ref_obj = sample_random_network_objectives(fitness, ref_key)

        x0 = np.asarray(eval_fitness.initial_vector())
        n_params = int(x0.size)
        elog.update_wandb_config({"n_params": n_params})
        elog.info("Parameter dimension d=%s", n_params)
        opt_kwargs_logged = {k: v for k, v in opt_kwargs.items() if k != "name"}
        elog.info("Optimizer kwargs: %s", opt_kwargs_logged)
        optimizer = create_optimizer(opt_name, mode=mode, **opt_kwargs_logged)

        elog.info("Budget: %s", asdict(budget))
        budget.mo_random_reference = np.asarray(random_ref_obj, dtype=float)
        budget.step_callback = lambda step, metrics: elog.log_train_step(step, metrics)
        budget.front_recorder = front_recorder_from_config(
            config, budget.max_evals or budget.resolved_grad_steps()
        )
        if opt_name in ("ngd", "ssbfgs") and hasattr(optimizer, "minimize_problem"):
            key, subkey = jax.random.split(key)
            result: RunResult = optimizer.minimize_problem(problem, budget, subkey)
            params = result.extras.get("params", problem.params)
        else:
            result = optimizer.minimize(eval_fitness, x0, budget)
            params = _apply_theta(problem, fitness, result.best_theta)

        run_mode = result.mode if result.mode else mode
        knee_idx: int | None = None
        metrics_knee: dict[str, Any] | None = None
        if (moo or result.mode == "moo") and "pareto_F" in result.extras:
            F = np.asarray(result.extras["pareto_F"])
            X = np.asarray(result.extras["pareto_X"])
            knee_idx = int(pick_min_total(F))
            metrics_knee = evaluate_knee_solution(problem, fitness, X, F)
            params = _apply_theta(problem, fitness, X[knee_idx])

        residuals = residual_on_grid(problem, params)
        metrics: dict[str, Any] = {
            "problem": problem_name,
            "optimizer": opt_name,
            "seed": seed,
            "group": group,
            "run_name": run_name,
            "n_evals": result.n_evals,
            "wall_time_s": result.wall_time_s,
            "mode": run_mode,
            "objective": objective_type(opt_name, mode=run_mode),
            "paradigm": paradigm(opt_name, mode=run_mode),
            "taxonomy": taxonomy_label(opt_name, mode=run_mode),
            "residuals": residuals,
            "best_fitness": np.asarray(result.best_fitness).tolist(),
            "n_params": n_params,
            "random_reference_objectives": np.asarray(random_ref_obj, dtype=float).tolist(),
            "nadir_objectives": np.asarray(nadir_point(random_ref_obj), dtype=float).tolist(),
        }

        elog.info(
            "Optimization finished: n_evals=%s wall_time_s=%.3f best_fitness=%s",
            result.n_evals,
            result.wall_time_s,
            np.asarray(result.best_fitness).tolist(),
        )
        elog.log_history(result.history)

        if problem.u_ref is not None:
            t_grid = jnp.linspace(problem.domain["tmin"], problem.domain["tmax"], 40)
            x_grid = jnp.linspace(problem.domain["xmin"], problem.domain["xmax"], 80)

            def predict_fn(z):
                return problem.u(z, params)

            rel_l2 = (
                metrics_knee.get("relative_l2")
                if knee_idx is not None and "relative_l2" in metrics_knee
                else relative_l2_error(predict_fn, problem.u_ref, t_grid, x_grid)
            )
            metrics["relative_l2"] = rel_l2

        if (moo or result.mode == "moo") and "pareto_F" in result.extras:
            F = np.asarray(result.extras["pareto_F"])
            X = np.asarray(result.extras["pareto_X"])
            metrics["single_solution"] = metrics_knee
            mo_metrics = mo_front_metrics(F, random_ref_obj)
            metrics.update(mo_metrics)
            metrics["selected_objectives"] = metrics_knee["objectives"]
            np.save(run_dir / "pareto_F.npy", F)
            np.save(run_dir / "pareto_X.npy", X)
            np.save(run_dir / "knee_theta.npy", np.asarray(X[knee_idx]))
            final_X = X
        else:
            # SOO: treat the single solution as a 1-point front in (L_pde, L_ic, L_bc).
            F = np.asarray(
                [
                    [
                        float(residuals["dyn_loss"]),
                        float(residuals["initial_condition"]),
                        float(residuals["boundary_loss"]),
                    ]
                ],
                dtype=float,
            )
            mo_metrics = mo_front_metrics(F, random_ref_obj)
            metrics.update(mo_metrics)
            metrics["selected_objectives"] = F[0].tolist()
            np.save(run_dir / "pareto_F.npy", F)
            final_X = np.asarray(result.best_theta)[None, :]

        # Pareto-front snapshots during training plus the final front (= pareto_F.npy).
        budget.front_recorder.finalize(
            step=int(result.extras.get("steps") or 0), evals=int(result.n_evals), F=F, X=final_X
        )
        budget.front_recorder.save(run_dir / "pareto_history.npz")

        _plot_objective_space_artifacts(
            run_dir=run_dir,
            problem_name=problem_name,
            opt_name=opt_name,
            result=result,
            highlight_idx=knee_idx,
        )

        plot_loss_curves(
            result.history,
            run_dir / "loss_curves.png",
            title=experiment_plot_title(problem_name, opt_name, "Loss curves"),
        )

        def predict_fn(z):
            return problem.u(z, params)

        plot_solution_field(
            predict_fn,
            problem.domain,
            run_dir / "solution.png",
            title=experiment_plot_title(problem_name, opt_name, "Solution"),
        )

        np.save(
            run_dir / "best_theta.npy",
            np.asarray(X[knee_idx] if knee_idx is not None else result.best_theta),
        )
        metrics["run_dir"] = str(run_dir)
        metrics["log_path"] = str(elog.log_path)
        metrics["log_subdir"] = log_subdir

        with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        budget_dict = {
            f.name: getattr(budget, f.name)
            for f in fields(budget)
            if f.name not in ("step_callback", "mo_random_reference", "front_recorder")
        }
        # The config this run actually used: the YAML plus defaults, overrides and paths.
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    **resolved_config,
                    "budget": budget_dict,
                    "log_path": str(elog.log_path),
                    "log_subdir": log_subdir,
                },
                f,
            )

        hist = result.history.get("total_loss") or []
        final_step = len(hist) if hist else None
        elog.log_metrics(wandb_final_metrics(metrics), step=final_step)
        elog.log_artifact_dir(run_dir, name=f"{run_name}-artifacts")
        elog.finish(metrics)
        return metrics
    except Exception:
        elog.logger.exception("Experiment failed")
        elog.finish()
        raise
