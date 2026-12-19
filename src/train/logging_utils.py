"""File and Weights & Biases logging for EvoPINN experiments."""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class WandbConfig:
    enabled: bool = True
    # No defaults: set in the config, with --wandb-project/--wandb-entity, or
    # $WANDB_PROJECT/$WANDB_ENTITY. Without an entity, W&B uses the account's default.
    project: str | None = None
    entity: str | None = None
    group: str | None = None
    name: str | None = None
    mode: str = "online"  # online | offline | disabled
    tags: list[str] | None = None
    notes: str | None = None


def setup_file_logger(log_path: Path, run_name: str) -> logging.Logger:
    """Create a logger that writes to ``log_path`` and stdout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"src.{run_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def resolve_wandb_group(
    cfg: dict[str, Any],
    *,
    defaults: dict[str, Any] | None = None,
    problem_name: str | None = None,
    optimizer_name: str | None = None,
    run_name: str | None = None,
) -> str:
    """Return a non-empty W&B group name (never ``None``)."""
    w = dict(cfg.get("wandb", {}) or {})
    defaults = defaults or {}
    group = w.get("group") or cfg.get("group") or defaults.get("group")
    if group:
        return str(group)
    if problem_name and optimizer_name:
        return f"{problem_name}_{optimizer_name}"
    if run_name:
        return str(run_name)
    return "evopinn"


_SEED_TAG_RE = re.compile(r"^seed\d+$", re.IGNORECASE)


def filter_wandb_tags(tags: list[str] | None) -> list[str]:
    """Drop seed tags (``seed0``, ``seed1``, …) from W&B run tags."""
    if not tags:
        return []
    return [t for t in tags if not _SEED_TAG_RE.match(str(t))]


def sanitize_wandb_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``config`` with seed fields removed for W&B ``config``."""
    out = dict(config)
    out.pop("seed", None)
    opt = out.get("optimizer")
    if isinstance(opt, dict):
        opt_copy = dict(opt)
        kwargs = opt_copy.get("kwargs")
        if isinstance(kwargs, dict):
            kwargs_copy = dict(kwargs)
            kwargs_copy.pop("seed", None)
            opt_copy["kwargs"] = kwargs_copy
        opt_copy.pop("seed", None)
        out["optimizer"] = opt_copy
    wandb_block = out.get("wandb")
    if isinstance(wandb_block, dict):
        wb = dict(wandb_block)
        wb["tags"] = filter_wandb_tags(list(wb.get("tags") or []))
        out["wandb"] = wb
    return out


def wandb_config_from_dict(
    cfg: dict[str, Any],
    *,
    defaults: dict[str, Any],
    problem_name: str | None = None,
    optimizer_name: str | None = None,
    run_name: str | None = None,
) -> WandbConfig:
    w = dict(cfg.get("wandb", {}) or {})
    group = resolve_wandb_group(
        cfg,
        defaults=defaults,
        problem_name=problem_name,
        optimizer_name=optimizer_name,
        run_name=run_name or defaults.get("name"),
    )
    raw_tags = list(w.get("tags", defaults.get("tags") or []))
    return WandbConfig(
        enabled=bool(w.get("enabled", defaults.get("enabled", True))),
        project=w.get("project") or defaults.get("project"),
        entity=w.get("entity") or defaults.get("entity"),
        group=group,
        name=w.get("name") or defaults.get("name"),
        mode=str(w.get("mode", defaults.get("mode", "online"))),
        tags=filter_wandb_tags(raw_tags),
        notes=w.get("notes", defaults.get("notes")),
    )


class ExperimentLogger:
    """Unified file + wandb logger for one experiment run."""

    def __init__(
        self,
        *,
        run_name: str,
        log_dir: Path,
        wandb_cfg: WandbConfig,
        config: dict[str, Any],
        log_filename: str = "run.log",
    ):
        self.run_name = run_name
        self.log_dir = Path(log_dir)
        self.log_path = self.log_dir / log_filename
        self.logger = setup_file_logger(self.log_path, run_name)
        self.wandb_cfg = wandb_cfg
        self._wandb_run = None
        self._config = config
        self._train_steps_logged = False
        self._wandb_config = sanitize_wandb_config(config)

        if wandb_cfg.enabled and wandb_cfg.mode != "disabled":
            self._init_wandb()

    def _init_wandb(self) -> None:
        try:
            import wandb
        except ImportError as exc:
            self.logger.warning("wandb not installed; skipping W&B logging (%s)", exc)
            return

        init_kwargs: dict[str, Any] = {
            "project": self.wandb_cfg.project,
            "entity": self.wandb_cfg.entity,
            "name": self.wandb_cfg.name or self.run_name,
            "group": self.wandb_cfg.group or self.run_name,
            "config": self._wandb_config,
            "mode": self.wandb_cfg.mode,
            "reinit": True,
        }
        if not init_kwargs["group"]:
            init_kwargs["group"] = self.run_name or "evopinn"
        self.wandb_cfg.group = str(init_kwargs["group"])
        if self.wandb_cfg.tags:
            init_kwargs["tags"] = self.wandb_cfg.tags
        if self.wandb_cfg.notes:
            init_kwargs["notes"] = self.wandb_cfg.notes

        self.logger.info(
            "Initializing wandb: project=%s entity=%s group=%s name=%s mode=%s",
            init_kwargs["project"],
            init_kwargs["entity"],
            init_kwargs["group"],
            init_kwargs["name"],
            init_kwargs["mode"],
        )
        try:
            self._wandb_run = wandb.init(**init_kwargs)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("wandb.init failed (%s); continuing with file logs only", exc)
            self._wandb_run = None

    def info(self, msg: str, *args: Any) -> None:
        self.logger.info(msg, *args)

    def warning(self, msg: str, *args: Any) -> None:
        self.logger.warning(msg, *args)

    def update_wandb_config(self, values: dict[str, Any]) -> None:
        """Merge static run metadata into the W&B run config (not step charts)."""
        if self._wandb_run is None:
            return
        import wandb

        wandb.config.update(values, allow_val_change=True)

    def log_train_step(self, step: int, metrics: dict[str, float]) -> None:
        """Stream one training step to W&B (step is 1-based, matching loss-curve plots)."""
        if self._wandb_run is None:
            return
        import wandb

        payload = {**wandb_train_step_metrics(metrics), **wandb_mo_train_metrics(metrics)}
        if payload:
            wandb.log(payload, step=int(step))
        self._train_steps_logged = True

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self._wandb_run is None:
            return
        import wandb

        wandb.log(metrics, step=step)

    def log_history(self, history: dict[str, list]) -> None:
        if self._wandb_run is None or self._train_steps_logged:
            return
        import wandb

        keys = [k for k, v in history.items() if isinstance(v, list) and v and k != "n_gen"]
        if not keys:
            return
        n = max(len(history[k]) for k in keys)
        for i in range(n):
            row: dict[str, float] = {}
            for k in keys:
                vals = history[k]
                if i < len(vals):
                    try:
                        row[k] = float(vals[i])
                    except (TypeError, ValueError):
                        continue
            payload = wandb_train_step_metrics(row)
            if payload:
                wandb.log(payload, step=i + 1)

    def log_artifact_dir(self, path: Path, name: str | None = None) -> None:
        if self._wandb_run is None:
            return
        try:
            import wandb

            art = wandb.Artifact(name or path.name, type="results")
            art.add_dir(str(path))
            self._wandb_run.log_artifact(art)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Failed to log wandb artifact: %s", exc)

    def finish(self, metrics: dict[str, Any] | None = None) -> None:
        if metrics:
            final_metrics = wandb_final_metrics(metrics)
            self.logger.info("Final metrics: %s", _flatten_metrics(metrics))
            if self._wandb_run is not None:
                for k, v in final_metrics.items():
                    self._wandb_run.summary[k] = v
        if self._wandb_run is not None:
            import wandb

            wandb.finish()
            self._wandb_run = None
        for h in list(self.logger.handlers):
            h.close()
            self.logger.removeHandler(h)


def wandb_loss_name(key: str) -> str:
    """W&B name of a loss: an objective's key with ``_loss`` added when it lacks it
    (``initial_condition`` -> ``initial_condition_loss``), and ``total_loss``."""
    if key in ("total", "total_loss"):
        return "total_loss"
    return key if key.endswith("_loss") else f"{key}_loss"


def _loss_keys(total: str) -> tuple[str, ...]:
    from src.problems.base import OBJECTIVES

    return (total, *OBJECTIVES)


def wandb_train_step_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Map one optimization step to ``{loss}/train`` W&B keys (the problem's objectives
    and the total)."""
    out: dict[str, float] = {}
    for src in _loss_keys("total_loss"):
        v = metrics.get(src)
        if isinstance(v, (int, float)):
            out[f"{wandb_loss_name(src)}/train"] = float(v)
    elapsed = metrics.get("elapsed_s")
    if isinstance(elapsed, (int, float)):
        out["time/elapsed_s"] = float(elapsed)  # wall-clock seconds since training started
    return out


def wandb_eval_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Final evaluation losses for W&B (from ``metrics['residuals']``)."""
    out: dict[str, float] = {}
    residuals = metrics.get("residuals")
    if not isinstance(residuals, dict):
        return out
    for src in _loss_keys("total"):
        v = residuals.get(src)
        if isinstance(v, (int, float)):
            out[f"{wandb_loss_name(src)}/eval"] = float(v)
    return out


_MO_STEP_METRIC_KEYS = (
    "spacing",
    "pareto_size",
)


def wandb_mo_train_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """MOO metrics streamed during optimization."""
    out: dict[str, float] = {}
    hv = metrics.get("hypervolume", metrics.get("hypervolume_3d"))
    if isinstance(hv, (int, float)):
        out["hypervolume/train"] = float(hv)
    nhv = metrics.get("normalized_hypervolume")
    if isinstance(nhv, (int, float)):
        out["norm_hypervolume/train"] = float(nhv)
    for key in _MO_STEP_METRIC_KEYS:
        v = metrics.get(key)
        if isinstance(v, (int, float)):
            out[f"mo_metrics/{key}"] = float(v)
    return out


def wandb_mo_eval_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Final MOO hypervolume metrics for W&B."""
    out: dict[str, float] = {}
    hv = metrics.get("hypervolume", metrics.get("hypervolume_3d"))
    if isinstance(hv, (int, float)):
        out["hypervolume/eval"] = float(hv)
    nhv = metrics.get("normalized_hypervolume")
    if isinstance(nhv, (int, float)):
        out["norm_hypervolume/eval"] = float(nhv)
    return out


def wandb_mo_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Backward-compatible alias for final MOO metrics."""
    return wandb_mo_eval_metrics(metrics)


def wandb_time_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """End-of-run wall-clock times (seconds) and the number of network evaluations."""
    out: dict[str, float] = {}
    for src, name in (("wall_time_s", "time/train_s"), ("run_time_s", "time/total_s")):
        v = metrics.get(src)
        if isinstance(v, (int, float)):
            out[name] = float(v)
    if isinstance(metrics.get("n_evals"), (int, float)):
        out["n_evals"] = float(metrics["n_evals"])
    return out


def wandb_test_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Losses on the test points for W&B (from ``metrics['test']``): one per
    objective of the problem (``pde``, ``ic``, ``bc``, ``tc``) and the ``total``."""
    test = metrics.get("test")
    if not isinstance(test, dict):
        return {}
    return {
        f"test/{name}": float(v)
        for name, v in test.items()
        if name != "seed" and not name.startswith("n_")
        and isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def wandb_solution_metrics(solution: dict[str, Any] | None) -> dict[str, float]:
    """The problem's measures of the solution (``solution/relative_l2``, and for HJB also
    ``relative_l1``, ``relative_w11``, ``max_abs_error``)."""
    return {
        f"solution/{name}": float(v)
        for name, v in (solution or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def wandb_final_metrics(
    metrics: dict[str, Any], solution: dict[str, Any] | None = None
) -> dict[str, float]:
    """All end-of-run W&B scalars: loss ``/eval``, test losses, MOO ``/eval``
    hypervolume, times, and the solution measures ``solution``."""
    return {
        **wandb_eval_metrics(metrics),
        **wandb_test_metrics(metrics),
        **wandb_mo_eval_metrics(metrics),
        **wandb_time_metrics(metrics),
        **wandb_solution_metrics(solution),
    }


def _flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in metrics.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}/{k}"
        if isinstance(v, dict):
            out.update(_flatten_metrics(v, key))
        elif isinstance(v, (list, tuple)):
            if all(isinstance(x, (int, float)) for x in v):
                out[key] = float(sum(v))
                for i, x in enumerate(v):
                    out[f"{key}_{i}"] = float(x)
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[key] = v
    return out
