"""Resolve experiment config and result directory paths."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def result_subdir_from_rel_path(rel_path: str | Path) -> str:
    """``burgers1d/soo/bp/adam/adam_seed0.yaml`` → ``burgers1d/soo/bp/adam/adam_seed0``."""
    return Path(rel_path).with_suffix("").as_posix()


def result_subdir_from_config_path(config_path: str | Path) -> str | None:
    """Derive nested result subdir from a config file under ``configs/``."""
    parts = Path(config_path).parts
    if "configs" not in parts:
        return None
    idx = parts.index("configs")
    return Path(*parts[idx + 1 :]).with_suffix("").as_posix()


def resolve_result_subdir(
    config: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    run_name: str | None = None,
) -> str:
    """Return the subdirectory under the results root for this experiment."""
    subdir = config.get("result_subdir")
    if subdir:
        return str(subdir).replace("\\", "/")
    if config_path is not None:
        derived = result_subdir_from_config_path(config_path)
        if derived:
            return derived
    if run_name:
        return run_name
    raise ValueError("Cannot resolve result subdir: need result_subdir, config_path, or run_name")


def resolve_run_dir(
    output_root: str | Path,
    config: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    run_name: str | None = None,
) -> Path:
    """Return the directory where run artifacts are stored."""
    root = Path(output_root)
    return root / resolve_result_subdir(config, config_path=config_path, run_name=run_name)


def report_snapshot_dir(reports_root: str | Path, when: datetime | None = None) -> Path:
    """``reports/YYYY-MM-DD/HH-MM-SS`` directory for one report generation."""
    when = when or datetime.now(timezone.utc)
    root = Path(reports_root)
    return root / when.strftime("%Y-%m-%d") / when.strftime("%H-%M-%S")


def legacy_run_dir(output_root: str | Path, run_name: str) -> Path:
    """Flat layout used before nested results (``results/<run_name>/``)."""
    return Path(output_root) / run_name


# Name of the config copy saved in each result folder; older runs used the second.
RUN_CONFIG_NAMES: tuple[str, ...] = ("config.yaml", "config_resolved.yaml")


def run_config_path(run_dir: str | Path) -> Path | None:
    """The config a run was trained with (its ``config.yaml``), or None if absent."""
    for name in RUN_CONFIG_NAMES:
        path = Path(run_dir) / name
        if path.exists():
            return path
    return None
