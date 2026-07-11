"""Helpers for discovering and resolving experiment YAML configs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from evopinn.paths import legacy_run_dir, resolve_run_dir, result_subdir_from_rel_path


def load_run_name(cfg_path: Path) -> str:
    """Return the canonical run name for a config file."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return str(cfg.get("run_name", cfg_path.stem))


def load_config_dict(cfg_path: Path) -> dict:
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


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


def resolve_config_path(configs_dir: Path, rel_path: str) -> Path:
    """Resolve a path that may be flat (legacy) or nested."""
    direct = configs_dir / rel_path
    if direct.exists():
        return direct

    stem = Path(rel_path).stem
    if "_seed" in stem:
        before_seed, seed_num = stem.rsplit("_seed", 1)
        for problem in ("burgers1d", "allen_cahn1d"):
            prefix = f"{problem}_"
            if before_seed.startswith(prefix):
                opt = before_seed[len(prefix) :]
                matches = list(
                    configs_dir.rglob(f"{problem}/**/{opt}/{opt}_seed{seed_num}.yaml")
                )
                if len(matches) == 1:
                    return matches[0]
                matches = list(configs_dir.rglob(f"{problem}/**/{opt}_seed{seed_num}.yaml"))
                if len(matches) == 1:
                    return matches[0]
        if before_seed.startswith("smoke_burgers1d_"):
            opt = before_seed[len("smoke_burgers1d_") :]
            matches = list(
                configs_dir.rglob(f"smoke/burgers1d/**/{opt}/{opt}_seed{seed_num}.yaml")
            )
            if len(matches) == 1:
                return matches[0]
            matches = list(configs_dir.rglob(f"smoke/burgers1d/**/{opt}_seed{seed_num}.yaml"))
            if len(matches) == 1:
                return matches[0]

    matches = list(configs_dir.rglob(Path(rel_path).name))
    if len(matches) == 1:
        return matches[0]
    return direct


def result_dir_for_config(
    results_root: Path,
    cfg_path: Path,
    configs_dir: Path,
) -> Path:
    """Preferred nested result directory for a config."""
    cfg = load_config_dict(cfg_path)
    rel = cfg_path.relative_to(configs_dir)
    if not cfg.get("result_subdir"):
        cfg = {**cfg, "result_subdir": result_subdir_from_rel_path(rel)}
    return resolve_run_dir(results_root, cfg, config_path=cfg_path, run_name=load_run_name(cfg_path))


def nested_result_dir_without_method(
    results_root: Path,
    cfg_path: Path,
    configs_dir: Path,
) -> Path | None:
    """Previous nested layout: ``.../paradigm/<opt>_seed<N>`` (no method folder)."""
    rel = cfg_path.relative_to(configs_dir).with_suffix("")
    parts = list(rel.parts)
    if len(parts) < 5:
        return None
    method, leaf = parts[-2], parts[-1]
    if not leaf.startswith(f"{method}_seed"):
        return None
    return results_root / Path(*parts[:-2]) / leaf


def find_result_dir(
    results_root: Path,
    cfg_path: Path,
    configs_dir: Path,
) -> Path | None:
    """Return an existing result dir (nested or legacy flat), if any."""
    nested = result_dir_for_config(results_root, cfg_path, configs_dir)
    legacy_nested = nested_result_dir_without_method(results_root, cfg_path, configs_dir)
    legacy = legacy_run_dir(results_root, load_run_name(cfg_path))
    for candidate in (nested, legacy_nested, legacy):
        if candidate is not None and (candidate / "metrics.json").exists():
            return candidate
    return None


def migrate_flat_results(results_root: Path, configs_dir: Path, *, dry_run: bool = False) -> list[str]:
    """Move legacy ``results/<run_name>/`` dirs into nested layout."""
    moves: list[str] = []
    configs_by_run = {}
    for cfg_path in discover_configs(configs_dir, include_smoke=True):
        configs_by_run[load_run_name(cfg_path)] = cfg_path

    skip_names = set()
    for entry in sorted(results_root.iterdir()):
        if not entry.is_dir() or entry.name in skip_names:
            continue
        # Already nested if parent is not results_root... only top-level flat dirs here
        cfg_path = configs_by_run.get(entry.name)
        if cfg_path is None:
            continue
        target = result_dir_for_config(results_root, cfg_path, configs_dir)
        if entry.resolve() == target.resolve():
            continue
        if target.exists():
            continue
        moves.append(f"{entry.name} -> {target.relative_to(results_root).as_posix()}")
        if dry_run:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(entry), str(target))
        _patch_run_dir(target, results_root)

    return moves


def migrate_nested_results(
    results_root: Path,
    configs_dir: Path,
    *,
    dry_run: bool = False,
) -> list[str]:
    """Move nested dirs from ``.../paradigm/<opt>_seed<N>`` to ``.../paradigm/<opt>/<opt>_seed<N>``."""
    moves: list[str] = []
    for cfg_path in discover_configs(configs_dir, include_smoke=True):
        target = result_dir_for_config(results_root, cfg_path, configs_dir)
        source = nested_result_dir_without_method(results_root, cfg_path, configs_dir)
        if source is None or not source.exists():
            continue
        if source.resolve() == target.resolve():
            continue
        if target.exists():
            continue
        moves.append(
            f"{source.relative_to(results_root).as_posix()} -> "
            f"{target.relative_to(results_root).as_posix()}"
        )
        if dry_run:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        _patch_run_dir(target, results_root)
    return moves


def migrate_all_results(
    results_root: Path,
    configs_dir: Path,
    *,
    dry_run: bool = False,
) -> list[str]:
    """Apply flat → nested and nested → method-folder migrations."""
    moves = migrate_flat_results(results_root, configs_dir, dry_run=dry_run)
    moves.extend(migrate_nested_results(results_root, configs_dir, dry_run=dry_run))
    return moves


def _patch_run_dir(run_dir: Path, results_root: Path) -> None:
    """Update stored paths after moving a result directory."""
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["run_dir"] = str(run_dir)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    resolved_path = run_dir / "config_resolved.yaml"
    if resolved_path.exists():
        resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        resolved["run_dir"] = str(run_dir)
        resolved["result_subdir"] = run_dir.relative_to(results_root).as_posix()
        resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
