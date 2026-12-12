"""Run a batch of experiment configs, then write the LaTeX comparison report."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from src.utils.configs import discover_configs, find_result_dir, resolve_config_path
from src.utils.paths import run_config_path
from src.utils.report.collect import collect_metrics
from src.utils.report.latex import write_latex_report

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    import os

    # Avoid Tk/matplotlib threading crashes when wandb uploads artifacts.
    os.environ.setdefault("MPLBACKEND", "Agg")

    parser = argparse.ArgumentParser(description="Run configs and write LaTeX report")
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Specific config YAML paths (default: curated comparison set)",
    )
    parser.add_argument("--configs-dir", type=str, default="configs")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--log-dir", type=str, default="logs", help="Batch summary logs (runs log to their results folder)")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--wandb-mode", type=str, default="online")
    parser.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="Glob under configs/ (recursive), e.g. 'burgers1d/**/adam_seed0.yaml'",
    )
    parser.add_argument("--skip-run", action="store_true", help="Only build report from existing results")
    parser.add_argument(
        "--all-configs",
        action="store_true",
        help="Run every non-smoke config in configs/ (all problems, optimizers, seeds)",
    )
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="Skip runs that already exist with the same budget as the YAML config",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even when metrics exist (e.g. after budget increase)",
    )
    args = parser.parse_args(argv)

    root = ROOT
    from src.train.runner import run_experiment

    configs_dir = root / args.configs_dir
    results_dir = root / args.results_dir
    log_dir = root / args.log_dir
    reports_dir = root / args.reports_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    def _should_run(cfg_path: Path) -> bool:
        if args.force:
            return True
        run_dir = find_result_dir(results_dir, cfg_path, configs_dir)
        if run_dir is None:
            return True
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            return True
        if not args.missing_only:
            return True
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        used_path = run_config_path(run_dir)
        if used_path is None:
            return True
        old = yaml.safe_load(used_path.read_text(encoding="utf-8"))
        return old.get("budget") != cfg.get("budget")

    if args.configs:
        config_paths = [
            Path(p) if Path(p).is_absolute() else resolve_config_path(configs_dir, p)
            for p in args.configs
        ]
    elif args.all_configs:
        config_paths = discover_configs(configs_dir, include_smoke=False)
    elif args.pattern:
        config_paths = sorted(configs_dir.rglob(args.pattern))
    else:
        # Curated comparison set: BP, representative BP-free, and MOO on both PDEs
        names = [
            "burgers1d/soo/bp/adam/adam_seed0.yaml",
            "burgers1d/soo/bp/ngd/ngd_seed0.yaml",
            "burgers1d/soo/bp/ssbfgs/ssbfgs_seed0.yaml",
            "burgers1d/soo/bp_free/cmaes/cmaes_seed0.yaml",
            "burgers1d/soo/bp_free/openes/openes_seed0.yaml",
            "burgers1d/soo/bp_free/de/de_seed0.yaml",
            "burgers1d/soo/bp_free/ga/ga_seed0.yaml",
            "burgers1d/soo/bp_free/ga_sbxpm/ga_sbxpm_seed0.yaml",
            "burgers1d/soo/bp_free/pso/pso_seed0.yaml",
            "burgers1d/moo/bp_free/nsga2/nsga2_seed0.yaml",
            "burgers1d/moo/bp_free/nsga3/nsga3_seed0.yaml",
            "burgers1d/moo/bp_free/mopso/mopso_seed0.yaml",
            "allen_cahn1d/soo/bp/adam/adam_seed0.yaml",
            "allen_cahn1d/soo/bp/ngd/ngd_seed0.yaml",
            "allen_cahn1d/soo/bp_free/cmaes/cmaes_seed0.yaml",
            "allen_cahn1d/soo/bp_free/openes/openes_seed0.yaml",
            "allen_cahn1d/moo/bp_free/nsga2/nsga2_seed0.yaml",
            "allen_cahn1d/moo/bp_free/mopso/mopso_seed0.yaml",
        ]
        config_paths = [configs_dir / n for n in names]

    config_paths = [p for p in config_paths if p.exists()]
    if args.missing_only and not args.force:
        config_paths = [p for p in config_paths if _should_run(p)]
    if not config_paths and not args.skip_run:
        print("No configs found to run.")
        return 1

    batch_log_dir = log_dir / "batch"
    batch_log_dir.mkdir(parents=True, exist_ok=True)
    batch_log = batch_log_dir / f"batch_run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.log"
    failures: list[str] = []

    if not args.skip_run:
        with open(batch_log, "w", encoding="utf-8") as blog:
            blog.write(f"Batch start {datetime.now(UTC).isoformat()}\n")
            for cfg_path in config_paths:
                rel = cfg_path.relative_to(configs_dir)
                blog.write(f"\n=== {rel.as_posix()} ===\n")
                blog.flush()
                print(f"Running {rel.as_posix()} ...")
                try:
                    metrics = run_experiment(
                        cfg_path,
                        output_dir=results_dir,
                        wandb_mode=args.wandb_mode,
                    )
                    blog.write(json.dumps(metrics, indent=2) + "\n")
                    print(
                        f"  done: residual={metrics.get('residuals', {}).get('total')} "
                        f"time={metrics.get('wall_time_s'):.2f}s"
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{cfg_path.name}: {exc}")
                    blog.write(f"FAILED: {exc}\n")
                    print(f"  FAILED: {exc}")
            blog.write(f"\nBatch end failures={len(failures)}\n")

    df = collect_metrics(results_dir)
    # Prefer non-smoke runs in the report if present
    if not df.empty and "run" in df.columns:
        df_report = df[~df["run"].astype(str).str.startswith("smoke_")].copy()
        if df_report.empty:
            df_report = df
    else:
        df_report = df

    tex = write_latex_report(
        df_report,
        reports_dir,
        title=r"EvoPINN: PINN Optimizer Comparison",
    )
    print(f"Wrote report snapshot: {tex}")
    if failures:
        print(f"{len(failures)} failures:")
        for f in failures:
            print(" -", f)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
