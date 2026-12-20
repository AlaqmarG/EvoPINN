"""Helpers for discovering and resolving experiment YAML configs."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.utils.paths import resolve_run_dir, result_subdir_from_rel_path


def discover_configs(
    configs_dir: Path,
    *,
    include_smoke: bool = False,
) -> list[Path]:
    """Return all experiment YAMLs under ``configs_dir`` (recursive)."""
    paths = sorted(configs_dir.rglob("*.yaml"))
    if include_smoke:
        return paths
    return [p for p in paths if "smoke" not in {part.lower() for part in p.parts}]


def result_dir_for_config(
    results_root: Path,
    cfg_path: Path,
    configs_dir: Path,
) -> Path:
    """Preferred nested result directory for a config."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_name = str(cfg.get("run_name", cfg_path.stem))
    if not cfg.get("result_subdir"):
        cfg = {**cfg, "result_subdir": result_subdir_from_rel_path(cfg_path.relative_to(configs_dir))}
    return resolve_run_dir(results_root, cfg, config_path=cfg_path, run_name=run_name)


def find_result_dir(
    results_root: Path,
    cfg_path: Path,
    configs_dir: Path,
) -> Path | None:
    """The config's result directory if it holds a finished run, else None."""
    run_dir = result_dir_for_config(results_root, cfg_path, configs_dir)
    return run_dir if (run_dir / "metrics.json").exists() else None
