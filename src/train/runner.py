"""Experiment runner: config → problem → optimizer → metrics/artifacts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from src.metrics.archive import hv_archive_mask
from src.metrics.forgetting import ForgettingProbe
from src.metrics.front_history import HISTORY_FILE, front_recorder_from_config
from src.metrics.knee_solution import evaluate_knee_solution
from src.metrics.nadir import load_nadir
from src.metrics.pareto import mo_front_metrics, nondominated_mask, pick_min_total
from src.metrics.residual import residual_on_grid
from src.metrics.testset import TestSetConfig, losses_on_test_set
from src.networks.params import replace_nn_params, unflatten_params
from src.objectives import PINNObjectives
from src.optimizers import RESAMPLING_OPTIMIZERS, create_optimizer, is_moo
from src.optimizers.base import Budget, RunResult
from src.optimizers.taxonomy import objective_type, paradigm, taxonomy_label
from src.problems.base import ProblemConfig, build_problem, precision
from src.sampling import make_sampling
from src.train.history import TOTAL_KEY
from src.train.logging_utils import (
    ExperimentLogger,
    wandb_config_from_dict,
    wandb_final_metrics,
)
from src.utils.paths import resolve_run_dir
from src.utils.viz import plot_solution_field, problem_plot_title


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
    parser.add_argument(
        "--wandb-mode", type=str, default=None, help="online|offline|disabled (or $WANDB_MODE)"
    )
    parser.add_argument("--wandb-project", type=str, default=None, help="or $WANDB_PROJECT")
    parser.add_argument("--wandb-entity", type=str, default=None, help="or $WANDB_ENTITY")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    args = parser.parse_args(argv)
    metrics = run_experiment(
        args.config,
        optimizer_name=args.optimizer,
        output_dir=args.output_dir,
        wandb_mode=args.wandb_mode,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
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
        weight_init=str(p.get("weight_init", "default")),
        scale_inputs=bool(p.get("scale_inputs", False)),
        dtype=str(p.get("dtype", "float64")),
        n_domain=int(p.get("n_domain", 256)),
        n_boundary=int(p.get("n_boundary", 128)),
        n_initial=int(p.get("n_initial", 128)),
        domain_batch_size=p.get("domain_batch_size"),
        border_batch_size=p.get("border_batch_size"),
        initial_batch_size=p.get("initial_batch_size"),
        tmax=float(p.get("tmax", 1.0)),
        sampling=make_sampling(p.get("sampling")),
        extra=dict(p.get("extra", {})),
    )


def budget_from_dict(cfg: dict[str, Any]) -> Budget:
    """Budget from ``budget:``."""
    b = cfg.get("budget", {})
    steps = b.get("max_steps")
    kwargs: dict[str, Any] = {
        "max_steps": None if steps is None else int(steps),
        "archive_size": b.get("archive_size"),
        "max_seconds": b.get("max_seconds"),
        "log_every": b.get("log_every"),
    }
    if "population_size" in b:
        kwargs["population_size"] = int(b["population_size"])
    return Budget(**kwargs)


@dataclass(frozen=True)
class _ScoredArchive:
    """End of a MOO run: the final population, its scored archive and the chosen member."""

    pop_F: np.ndarray  # objectives of every member of the final population
    pop_X: np.ndarray  # their weight vectors
    in_archive: np.ndarray  # which members the archive keeps
    knee_x: np.ndarray  # weights of the member chosen from the archive
    knee_metrics: dict[str, Any]

    @property
    def F(self) -> np.ndarray:
        """Objectives of the archive members."""
        return self.pop_F[self.in_archive]


def _apply_theta(problem, fitness: PINNObjectives, theta: np.ndarray):
    nn = unflatten_params(jnp.asarray(theta), fitness.unravel)
    params = replace_nn_params(fitness.base_params, nn)
    problem.params = params
    return params


def _default_group(problem_name: str, optimizer_name: str) -> str:
    return f"{problem_name}_{optimizer_name}"


def _default_run_name(problem_name: str, opt_name: str, seed: int) -> str:
    return f"{problem_name}_{opt_name}_seed{seed}"


def run_experiment(config: dict[str, Any] | str | Path, **kwargs: Any) -> dict[str, Any]:
    """Run one training experiment and write artifacts + logs.

    It runs in the precision of ``problem.dtype`` (float64 unless set). Keyword arguments
    are those of ``_run_experiment``.
    """
    jax.config.update("jax_enable_x64", True)
    cfg = config if isinstance(config, dict) else load_config(config)
    with precision(str(cfg.get("problem", {}).get("dtype", "float64"))):
        return _run_experiment(config, **kwargs)


def _run_experiment(
    config: dict[str, Any] | str | Path,
    *,
    optimizer_name: str | None = None,
    output_dir: str | Path | None = None,
    wandb_mode: str | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    t_run = time.perf_counter()
    wandb_mode = wandb_mode or os.environ.get("WANDB_MODE") or None
    config_path = None if isinstance(config, dict) else str(config)
    if not isinstance(config, dict):
        config = load_config(config)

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

    wandb_defaults = {
        "enabled": True,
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
    # Shell overrides: argument, then $WANDB_PROJECT / $WANDB_ENTITY, then the config.
    wcfg.project = wandb_project or os.environ.get("WANDB_PROJECT") or wcfg.project
    wcfg.entity = wandb_entity or os.environ.get("WANDB_ENTITY") or wcfg.entity
    wcfg.group = wcfg.group or group
    group = wcfg.group
    if wandb_mode is not None:
        wcfg.mode = wandb_mode
        if wandb_mode == "disabled":
            wcfg.enabled = False
    if wcfg.enabled and wcfg.mode != "disabled" and not wcfg.project:
        raise ValueError(
            "No W&B project set: pass --wandb-project or set $WANDB_PROJECT "
            "(or turn W&B off with --wandb-mode disabled)"
        )

    resolved_config = {
        **config,
        # Record the W&B mode actually used (a --wandb-mode override wins).
        "wandb": {
            **(config.get("wandb") or {}),
            "project": wcfg.project,
            "entity": wcfg.entity,
            "mode": wcfg.mode,
            "enabled": wcfg.enabled,
        },
        "optimizer_resolved": opt_name,
        "run_name": run_name,
        "group": group,
        "result_subdir": result_subdir,
        "config_path": config_path,
    }
    elog = ExperimentLogger(
        run_name=run_name,
        log_dir=run_dir,  # run.log sits with the run's results
        wandb_cfg=wcfg,
        config=resolved_config,
    )
    elog.info("Starting run %s (group=%s, seed=%s)", run_name, group, seed)
    elog.info("Log file: %s", elog.log_path)
    elog.info("Problem=%s optimizer=%s mode=%s", problem_name, opt_name, mode)

    try:
        pcfg = problem_config_from_dict(config)
        if pcfg.sampling is not None and pcfg.sampling.changes and (
            opt_name not in RESAMPLING_OPTIMIZERS
        ):
            raise ValueError(
                f"problem.sampling {pcfg.sampling.name!r} changes the points during "
                f"training, which only {sorted(RESAMPLING_OPTIMIZERS)} can follow, "
                f"not {opt_name}"
            )
        budget = budget_from_dict(config)
        key = jax.random.PRNGKey(seed)
        problem = build_problem(problem_name, pcfg, key)
        elog.info(
            "Built problem; collocation n=%s, sampling %s",
            pcfg.n_domain,
            pcfg.sampling.describe() if pcfg.sampling is not None else "the problem's own",
        )

        fitness = PINNObjectives.from_problem(problem, freeze_batch=True)
        moo = is_moo(opt_name, mode=mode) or mode == "moo"
        if moo:
            eval_fitness: Any = fitness
        else:
            eval_fitness = fitness.with_weights(jnp.ones(fitness.n_objectives()))

        # Fixed nadir for this problem and architecture, shared by all seeds and methods
        # (configs/nadir.json). As a 1-row matrix its per-objective max is the nadir.
        labels = [o.label for o in problem.objectives]
        nadir = load_nadir(
            problem_name,
            pcfg.width,
            pcfg.depth,
            labels=labels,
            weight_init=pcfg.weight_init,
            scale_inputs=pcfg.scale_inputs,
            dtype=pcfg.dtype,
        )
        random_ref_obj = nadir.reshape(1, -1)
        elog.info("Objectives: %s", ", ".join(labels))
        elog.info("Nadir (%s): %s", ", ".join(labels), nadir.tolist())

        x0 = np.asarray(eval_fitness.initial_vector())
        n_params = int(x0.size)
        elog.update_wandb_config({"n_params": n_params})
        elog.info("Parameter dimension d=%s", n_params)
        opt_kwargs_logged = {k: v for k, v in opt_kwargs.items() if k != "name"}
        elog.info("Optimizer kwargs: %s", opt_kwargs_logged)
        optimizer = create_optimizer(opt_name, mode=mode, **opt_kwargs_logged)

        elog.info("Budget: %s", asdict(budget))
        budget.mo_random_reference = np.asarray(random_ref_obj, dtype=float)
        # Logged steps carry the wall-clock seconds since training started
        # (``time/elapsed_s`` in W&B). NGD/ssBFGS (jinns) report their steps only after
        # the solve, so their steps carry no time.
        t_train: list[float] = []
        live_steps = opt_name not in ("ngd", "ssbfgs")

        def log_step(step: int, step_metrics: dict[str, float]) -> None:
            if live_steps and t_train:
                step_metrics = {**step_metrics, "elapsed_s": time.perf_counter() - t_train[0]}
            elog.log_train_step(step, step_metrics)

        budget.step_callback = log_step
        if moo and budget.archive_size is None:
            budget.archive_size = budget.resolved_archive_size()
        budget.front_recorder = front_recorder_from_config(
            config,
            budget.resolved_steps(),
            archive_size=budget.archive_size if moo else None,
            nadir=nadir,
        )
        if config.get("probe"):
            budget.probe = ForgettingProbe(eval_fitness, config["probe"]["every"], seed)
        t_train.append(time.perf_counter())
        if opt_name in ("ngd", "ssbfgs") and hasattr(optimizer, "minimize_problem"):
            key, subkey = jax.random.split(key)
            result: RunResult = optimizer.minimize_problem(problem, budget, subkey)
            params = result.extras.get("params", problem.params)
        else:
            result = optimizer.minimize(eval_fitness, x0, budget)
            params = _apply_theta(problem, fitness, result.best_theta)

        run_mode = result.mode if result.mode else mode
        archive: _ScoredArchive | None = None  # MOO runs only
        if (moo or result.mode == "moo") and "population_F" in result.extras:
            # Score the Pareto archive of the final population (at most archive_size
            # members, by hypervolume contribution); the optimizer never saw it.
            pop_F = np.asarray(result.extras["population_F"], dtype=float)
            pop_X = np.asarray(result.extras["population_params"], dtype=float)
            in_archive = hv_archive_mask(pop_F, nadir, budget.resolved_archive_size())
            F, X = pop_F[in_archive], pop_X[in_archive]
            knee_x = X[int(pick_min_total(F))]
            archive = _ScoredArchive(
                pop_F=pop_F,
                pop_X=pop_X,
                in_archive=in_archive,
                knee_x=knee_x,
                knee_metrics=evaluate_knee_solution(problem, fitness, X, F),
            )
            params = _apply_theta(problem, fitness, knee_x)

        residuals = residual_on_grid(problem, params)
        metrics: dict[str, Any] = {
            "problem": problem_name,
            "optimizer": opt_name,
            "seed": seed,
            "group": group,
            "run_name": run_name,
            "n_evals": result.n_evals,
            "wall_time_s": result.wall_time_s,  # training loop
            "mode": run_mode,
            "objective": objective_type(opt_name, mode=run_mode),
            "paradigm": paradigm(opt_name, mode=run_mode),
            "taxonomy": taxonomy_label(opt_name, mode=run_mode),
            "objectives": list(problem.objective_names),
            "residuals": residuals,
            "best_fitness": np.asarray(result.best_fitness).tolist(),
            "n_params": n_params,
            "nadir_objectives": nadir.tolist(),
        }

        # Scored on fixed points that differ from the training points (the same
        # for every method and seed); problem.data is not touched.
        metrics["test"] = losses_on_test_set(
            problem, params, TestSetConfig.from_dict(config.get("test"))
        )

        elog.info(
            "Optimization finished: n_evals=%s wall_time_s=%.3f best_fitness=%s",
            result.n_evals,
            result.wall_time_s,
            np.asarray(result.best_fitness).tolist(),
        )
        elog.log_history(result.history)

        # The problem's own measures of the solution (for MOO, of the selected member,
        # whose weights ``params`` now holds).
        solution = problem.solution_metrics(params)
        metrics.update(solution)

        # Front metrics, then the fronts during training plus the end of the run, with
        # weights: for MOO the final population's non-dominated members with the
        # archive marked, for SOO the single solution.
        end_step = int(result.extras.get("steps") or 0)
        if archive is not None:
            metrics["single_solution"] = archive.knee_metrics
            mo_metrics = mo_front_metrics(archive.F, random_ref_obj)  # on the archive
            metrics.update(mo_metrics)
            metrics["archive_size"] = int(budget.resolved_archive_size())
            metrics["front_size"] = int(nondominated_mask(archive.pop_F).sum())
            metrics["selected_objectives"] = archive.knee_metrics["objectives"]
            np.save(run_dir / "knee_params.npy", np.asarray(archive.knee_x))
            budget.front_recorder.finalize(
                step=end_step,
                evals=int(result.n_evals),
                F=archive.pop_F,
                params=archive.pop_X,
                in_archive=archive.in_archive,
            )
        else:
            # SOO: treat the single solution as a 1-point front of the problem's objectives.
            F = np.asarray(
                [[float(residuals[k]) for k in problem.objective_names]], dtype=float
            )
            mo_metrics = mo_front_metrics(F, random_ref_obj)
            metrics.update(mo_metrics)
            metrics["selected_objectives"] = F[0].tolist()
            budget.front_recorder.finalize(
                step=end_step,
                evals=int(result.n_evals),
                F=F,
                params=np.asarray(result.best_theta)[None, :],
            )
        budget.front_recorder.save(run_dir / HISTORY_FILE)
        if budget.probe is not None:
            budget.probe.save(run_dir / "probe.npz")

        def predict_fn(z):
            return problem.u(z, params)

        plot_solution_field(
            predict_fn,
            problem.domain,
            run_dir / "solution.png",
            title=problem_plot_title(problem_name),
        )

        np.save(
            run_dir / "best_params.npy",
            np.asarray(archive.knee_x if archive is not None else result.best_theta),
        )
        # Per-step losses of the problem's objectives and their total, saved here too
        # because W&B may be off.
        loss_history: dict[str, Any] = {
            k: np.asarray(result.history[k], dtype=float)
            for k in (*problem.objective_names, TOTAL_KEY)
            if result.history.get(k)
        }
        if loss_history:
            # numpy's stub could match a key to ``allow_pickle: bool``, hence ``Any``.
            np.savez(run_dir / "loss_history.npz", **loss_history)
        metrics["run_dir"] = str(run_dir)
        metrics["log_path"] = str(elog.log_path)
        # Whole run: setup, training, evaluation and saving (not the W&B upload).
        metrics["run_time_s"] = time.perf_counter() - t_run
        elog.info(
            "Wall-clock time: training %.1f s, whole run %.1f s",
            result.wall_time_s,
            metrics["run_time_s"],
        )

        with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        budget_dict = {
            f.name: getattr(budget, f.name)
            for f in fields(budget)
            if f.name not in ("step_callback", "mo_random_reference", "front_recorder", "probe")
        }
        # The config this run actually used: the YAML plus defaults, overrides and paths.
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    **resolved_config,
                    "budget": budget_dict,
                    "log_path": str(elog.log_path),
                },
                f,
            )

        hist = result.history.get("total_loss") or []
        final_step = len(hist) if hist else None
        elog.log_metrics(wandb_final_metrics(metrics, solution), step=final_step)
        elog.log_artifact_dir(run_dir, name=f"{run_name}-artifacts")
        elog.finish(metrics)
        return metrics
    except Exception:
        elog.logger.exception("Experiment failed")
        elog.finish()
        raise
