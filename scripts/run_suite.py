"""Batch-run experiment configs and write a LaTeX comparison report."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from scripts.report_specs import (
    L_BC,
    L_IC,
    L_PDE,
    L_TOTAL,
    L_VECTOR,
    problem_setup_section,
    training_objectives_section,
)
from scripts.config_paths import (
    discover_configs,
    find_result_dir,
    resolve_config_path,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def recompute_knee_from_run(run_dir: Path) -> dict[str, Any] | None:
    """Rebuild knee single-solution metrics from saved Pareto artifacts."""
    import jax

    from evopinn.metrics.knee_solution import evaluate_knee_solution

    f_path = run_dir / "pareto_F.npy"
    x_path = run_dir / "pareto_X.npy"
    cfg_path = run_dir / "config_resolved.yaml"
    if not (f_path.exists() and x_path.exists() and cfg_path.exists()):
        return None

    jax.config.update("jax_enable_x64", True)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    from evopinn.fitness import PINNFitness
    from evopinn.problems.base import build_problem
    from evopinn.train.runner import problem_config_from_dict

    seed = int(cfg.get("seed", 0))
    problem_name = cfg["problem"]["name"]
    key = jax.random.PRNGKey(seed)
    problem = build_problem(problem_name, problem_config_from_dict(cfg), key)
    fitness = PINNFitness.from_problem(problem, freeze_batch=True)
    return evaluate_knee_solution(
        problem,
        fitness,
        np.load(x_path),
        np.load(f_path),
    )


def _apply_single_solution_row(row: dict[str, Any], m: dict[str, Any]) -> None:
    """Populate scalar comparison fields (knee for MOO, best for SOO)."""
    ss = m.get("single_solution") or {}
    res = (ss.get("residuals") if ss else None) or m.get("residuals") or {}
    row["residual_total"] = res.get("total")
    row["dyn_loss"] = res.get("dyn_loss")
    row["ic_loss"] = res.get("initial_condition")
    row["bc_loss"] = res.get("boundary_loss")
    row["relative_l2"] = ss.get("relative_l2", m.get("relative_l2"))


def _moo_mask(df: pd.DataFrame, is_moo) -> pd.Series:
    """Rows of MOO runs (MOO/EA, or MOO/GD gradient optimizers with mode == "moo")."""
    modes = df["mode"] if "mode" in df.columns else pd.Series([None] * len(df), index=df.index)
    return pd.Series(
        [is_moo(str(o), mode=None if pd.isna(m) else str(m)) for o, m in zip(df["optimizer"], modes)],
        index=df.index,
    )


def _enrich_knee_single_solution(df: pd.DataFrame, results_dir: Path, is_moo) -> pd.DataFrame:
    out = df.copy()
    moo_mask = _moo_mask(out, is_moo)
    if not moo_mask.any():
        return out
    sys.path.insert(0, str(_repo_root() / "src"))
    for idx, row in out[moo_mask].iterrows():
        if row.get("single_solution_source") == "min_total":
            continue
        run_dir = Path(str(row.get("run_dir") or results_dir / str(row["run"])))
        knee = recompute_knee_from_run(run_dir)
        if knee is None:
            continue
        res = knee.get("residuals") or {}
        out.at[idx, "residual_total"] = res.get("total")
        out.at[idx, "dyn_loss"] = res.get("dyn_loss")
        out.at[idx, "ic_loss"] = res.get("initial_condition")
        out.at[idx, "bc_loss"] = res.get("boundary_loss")
        out.at[idx, "relative_l2"] = knee.get("relative_l2")
        out.at[idx, "single_solution_source"] = "min_total"
    return out


def collect_metrics(results_dir: Path) -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(results_dir.glob("**/metrics.json")):
        with open(metrics_path, encoding="utf-8") as f:
            m = json.load(f)
        row = {
            "run": m.get("run_name", metrics_path.parent.name),
            "run_dir": str(metrics_path.parent),
            "problem": m.get("problem"),
            "optimizer": m.get("optimizer"),
            "seed": m.get("seed"),
            "group": m.get("group"),
            "mode": m.get("mode"),
            "n_evals": m.get("n_evals"),
            "wall_time_s": m.get("wall_time_s"),
            "relative_l2": None,
            "residual_total": None,
            "dyn_loss": None,
            "ic_loss": None,
            "bc_loss": None,
            "pareto_size": m.get("pareto_size"),
            "hypervolume": m.get("hypervolume") or m.get("hypervolume_3d"),
            "normalized_hypervolume": m.get("normalized_hypervolume"),
            "nadir_objectives": m.get("nadir_objectives"),
            "random_reference_objectives": m.get("random_reference_objectives"),
            "spacing": m.get("spacing"),
            "igd": m.get("igd"),
            "log_path": m.get("log_path"),
            "single_solution_source": (m.get("single_solution") or {}).get("selection"),
        }
        _apply_single_solution_row(row, m)
        bf = m.get("best_fitness")
        row["best_fitness"] = float(sum(bf)) if isinstance(bf, list) else bf
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    sys.path.insert(0, str(_repo_root() / "src"))
    from evopinn.metrics.pareto import (
        build_reference_front,
        hypervolume_nd,
        hypervolume_ref_point,
        inverted_generational_distance,
        normalized_hypervolume,
        spacing_metric,
    )
    from evopinn.optimizers import is_moo
    from evopinn.optimizers.taxonomy import objective_type

    df["objective"] = df.apply(
        lambda r: objective_type(str(r["optimizer"]), mode=r.get("mode")),
        axis=1,
    )
    df = _enrich_front_metrics(
        df,
        results_dir,
        build_reference_front,
        hypervolume_nd,
        hypervolume_ref_point,
        normalized_hypervolume,
        inverted_generational_distance,
        spacing_metric,
        is_moo,
    )
    df = _enrich_knee_single_solution(df, results_dir, is_moo)
    from scripts.comparison_table import categorize_comparison_df

    return categorize_comparison_df(df)


def _objective_front_from_row(row: pd.Series) -> np.ndarray | None:
    """Build a 1-point objective front from per-term losses (SOO single solution)."""
    vals = (row.get("dyn_loss"), row.get("ic_loss"), row.get("bc_loss"))
    if any(v is None or (isinstance(v, float) and pd.isna(v)) for v in vals):
        return None
    return np.asarray([[float(vals[0]), float(vals[1]), float(vals[2])]], dtype=float)


def _load_pareto_fronts(df: pd.DataFrame, results_dir: Path, is_moo) -> dict[str, np.ndarray]:
    """Load saved Pareto objective matrices keyed by run name."""
    pareto_by_run: dict[str, np.ndarray] = {}
    moo_mask = _moo_mask(df, is_moo)
    for _, row in df[moo_mask].iterrows():
        run_dir = Path(str(row.get("run_dir") or results_dir / str(row["run"])))
        f_path = run_dir / "pareto_F.npy"
        if f_path.exists():
            pareto_by_run[str(row["run"])] = np.load(f_path)
    return pareto_by_run


def _enrich_front_metrics(
    df: pd.DataFrame,
    results_dir: Path,
    build_reference_front,
    hypervolume_nd,
    hypervolume_ref_point,
    normalized_hypervolume,
    inverted_generational_distance,
    spacing_metric,
    is_moo,
) -> pd.DataFrame:
    """Compute front-quality metrics for MOO Pareto sets and SOO single solutions."""
    out = df.copy()
    pareto_by_run = _load_pareto_fronts(out, results_dir, is_moo)

    moo_mask = _moo_mask(out, is_moo)
    ref_by_problem: dict[str, np.ndarray] = {}
    ref_point_by_problem: dict[str, np.ndarray] = {}
    for problem, sub in out[moo_mask].groupby("problem"):
        fronts = [
            pareto_by_run[str(r["run"])]
            for _, r in sub.iterrows()
            if str(r["run"]) in pareto_by_run
        ]
        ref = build_reference_front(fronts)
        ref_by_problem[str(problem)] = ref
        if ref.size:
            ref_point_by_problem[str(problem)] = ref.max(axis=0) * 1.1 + 1e-6

    for idx, row in out.iterrows():
        run = str(row["run"])
        problem = str(row["problem"])
        soo = not is_moo(str(row["optimizer"]))
        F = pareto_by_run.get(run)
        if F is None:
            F = _objective_front_from_row(row)
        if F is None:
            continue

        ref = ref_by_problem.get(problem)
        ref_point = ref_point_by_problem.get(problem)
        random_ref = row.get("random_reference_objectives")
        random_ref_arr = None
        if random_ref is not None and not (isinstance(random_ref, float) and pd.isna(random_ref)):
            random_ref_arr = np.asarray(random_ref, dtype=float)
            if random_ref_arr.ndim == 1:
                random_ref_arr = random_ref_arr.reshape(1, -1)

        if soo or pd.isna(out.at[idx, "hypervolume"]):
            if random_ref_arr is not None:
                shared_ref = hypervolume_ref_point(F, random_ref_arr)
            elif ref_point is not None:
                shared_ref = ref_point
            else:
                shared_ref = None
            if shared_ref is not None:
                out.at[idx, "hypervolume"] = hypervolume_nd(F, ref_point=shared_ref)
            else:
                out.at[idx, "hypervolume"] = hypervolume_nd(F)
        if random_ref_arr is not None and (
            soo or pd.isna(out.at[idx, "normalized_hypervolume"])
        ):
            out.at[idx, "normalized_hypervolume"] = normalized_hypervolume(F, random_ref_arr)
        if (soo or pd.isna(out.at[idx, "igd"])) and ref is not None and ref.size:
            out.at[idx, "igd"] = inverted_generational_distance(F, ref)
        if soo or pd.isna(out.at[idx, "spacing"]):
            out.at[idx, "spacing"] = spacing_metric(F)
        if soo:
            out.at[idx, "pareto_size"] = 1.0

    return out


def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "--"
    if isinstance(x, (int, float)):
        if abs(x) >= 1e3 or (abs(x) > 0 and abs(x) < 1e-3):
            return f"{x:.3e}"
        return f"{x:.{nd}f}"
    return str(x)


def _tex_escape(s: object) -> str:
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def _method_name(optimizer: str) -> str:
    sys.path.insert(0, str(_repo_root() / "src"))
    from evopinn.optimizers.taxonomy import optimizer_display_name

    return _tex_escape(optimizer_display_name(optimizer))


def _problem_name(problem: str) -> str:
    sys.path.insert(0, str(_repo_root() / "src"))
    from evopinn.optimizers.taxonomy import problem_display_name

    return _tex_escape(problem_display_name(problem))


def _agg_keys(df: pd.DataFrame) -> list[str]:
    """Aggregate per taxonomy too, so SOO/GD and MOO/GD runs of one optimizer stay apart."""
    return ["problem", "taxonomy", "optimizer"] if "taxonomy" in df.columns else ["problem", "optimizer"]


def _method_label(row: pd.Series) -> str:
    """Table label; MOO/GD rows get a "(MOO)" suffix to tell them from SOO/GD."""
    label = _method_name(row["optimizer"])
    if str(row.get("taxonomy", "")) == "MOO/GD":
        label += " (MOO)"
    return label


def _aggregate_single_solution(df: pd.DataFrame) -> pd.DataFrame:
    from scripts.comparison_table import sort_aggregated_by_taxonomy

    if df.empty:
        return df
    agg = (
        df.groupby(_agg_keys(df), as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            mean_n_evals=("n_evals", "mean"),
            mean_residual_total=("residual_total", "mean"),
            mean_relative_l2=("relative_l2", "mean"),
            mean_dyn_loss=("dyn_loss", "mean"),
            mean_ic_loss=("ic_loss", "mean"),
            mean_bc_loss=("bc_loss", "mean"),
        )
    )
    return sort_aggregated_by_taxonomy(agg)


def _aggregate_multi_solution(df: pd.DataFrame) -> pd.DataFrame:
    from scripts.comparison_table import sort_aggregated_by_taxonomy

    if df.empty:
        return df
    out = df.copy()
    out["pareto_size"] = out["pareto_size"].where(out["objective"] == "moo", 1.0)
    agg = (
        out.groupby(_agg_keys(out), as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            mean_pareto_size=("pareto_size", "mean"),
            mean_hypervolume=("hypervolume", "mean"),
            mean_normalized_hypervolume=("normalized_hypervolume", "mean"),
            mean_igd=("igd", "mean"),
            mean_spacing=("spacing", "mean"),
            mean_n_evals=("n_evals", "mean"),
        )
    )
    return sort_aggregated_by_taxonomy(agg)


def write_latex_report(df: pd.DataFrame, reports_dir: Path, title: str) -> Path:
    from evopinn.paths import report_snapshot_dir

    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    snap_dir = report_snapshot_dir(reports_dir, now)
    snap_dir.mkdir(parents=True, exist_ok=True)
    tex_path = snap_dir / "report.tex"

    lines: list[str] = []
    lines.append(r"\documentclass[11pt]{article}")
    lines.append(r"\usepackage[margin=1in]{geometry}")
    lines.append(r"\usepackage{amsmath,amssymb}")
    lines.append(r"\usepackage{booktabs}")
    lines.append(r"\usepackage{longtable}")
    lines.append(r"\usepackage{siunitx}")
    lines.append(r"\usepackage{graphicx}")
    lines.append(r"\usepackage{hyperref}")
    lines.append(r"\title{" + title + r"}")
    lines.append(r"\author{EvoPINN automated evaluation}")
    lines.append(r"\date{" + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + r"}")
    lines.append(r"\begin{document}")
    lines.append(r"\maketitle")
    lines.append(r"\section{Overview}")
    lines.append(
        "This report compares all PINN training methods in two views: a "
        "\\textbf{single-solution comparison} (one representative solution per method; "
        "MOEAs use the Pareto member with minimum $\\mathcal{L}_{\\mathrm{total}}$) and a "
        "\\textbf{multi-solution comparison} (Pareto-front quality metrics for MOEAs; "
        "SOO methods appear with $|P|=1$ and non-applicable front scores). "
        "Table entries are means over independent random seeds per method."
    )

    if df.empty:
        lines.append(r"\paragraph{Warning.} No metrics were found.")
        lines.append(r"\end{document}")
        text = "\n".join(lines) + "\n"
        tex_path.write_text(text, encoding="utf-8")
        return tex_path

    single_agg = _aggregate_single_solution(df)
    multi_agg = _aggregate_multi_solution(df)

    lines.extend(problem_setup_section(df))
    lines.extend(training_objectives_section())

    lines.append(r"\section{Single-solution comparison}\label{sec:single-solution}")
    lines.append(
        "Per-method means over seeds. SOO: best training solution; MOO: minimum "
        "$\\mathcal{L}_{\\mathrm{total}}$ on the final Pareto set. Loss columns match Table~\\ref{tab:loss-terms}. "
        f"Lower ${L_TOTAL}$ and Rel.\\ $L_2$ are better."
    )
    if single_agg.empty:
        lines.append("No runs found.")
    else:
        for problem, sub in single_agg.groupby("problem"):
            lines.append(rf"\subsection{{{_problem_name(problem)}}}")
            lines.append(r"\resizebox{\textwidth}{!}{%")
            lines.append(r"\begin{tabular}{lrrrrrrr}")
            lines.append(
                rf"\toprule Method & Seeds & Evals & ${L_TOTAL}$ & Rel.\ $L_2$ & "
                rf"${L_PDE}$ & ${L_IC}$ & ${L_BC}$ \\"
            )
            lines.append(r"\midrule")
            for _, r in sub.iterrows():
                lines.append(
                    f"{_method_label(r)} & {int(r['n_seeds'])} & "
                    f"{_fmt(r['mean_n_evals'], 0)} & "
                    f"{_fmt(r['mean_residual_total'])} & {_fmt(r['mean_relative_l2'])} & "
                    f"{_fmt(r['mean_dyn_loss'])} & {_fmt(r['mean_ic_loss'])} & "
                    f"{_fmt(r['mean_bc_loss'])} \\\\"
                )
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}%")
            lines.append(r"}")

    lines.append(r"\section{Multi-solution comparison}\label{sec:multi-solution}")
    lines.append(
        f"Pareto-front quality for ${L_VECTOR}$ (MOO Pareto sets; SOO single solutions with "
        f"$|P|=1$). HV is 3-objective hypervolume with a dominating reference corner "
        f"(higher is better). NHV (nadir-normalized hypervolume) divides each objective by "
        f"the per-axis nadir from 16 default-initialized networks, then computes "
        f"$\\mathrm{{HV}}(F/\\mathrm{{nadir}},\\,\\mathbf{{r}}=(1,1,1))$ in that scaled "
        f"space (higher is better). IGD and spacing use the same "
        "reference front built from the union of all MOO runs on each problem (lower is better). "
        "Table values are means over seeds."
    )
    if multi_agg.empty:
        lines.append("No runs found.")
    else:
        for problem, sub in multi_agg.groupby("problem"):
            lines.append(rf"\subsection{{{_problem_name(problem)}}}")
            lines.append(r"\resizebox{\textwidth}{!}{%")
            lines.append(r"\begin{tabular}{lrrrrrrrr}")
            lines.append(
                r"\toprule Method & Seeds & $|P|$ & HV & NHV & "
                r"IGD & Spacing & Evals \\"
            )
            lines.append(r"\midrule")
            for _, r in sub.iterrows():
                lines.append(
                    f"{_method_label(r)} & {int(r['n_seeds'])} & "
                    f"{_fmt(r['mean_pareto_size'], 1)} & {_fmt(r['mean_hypervolume'])} & "
                    f"{_fmt(r['mean_normalized_hypervolume'])} & "
                    f"{_fmt(r['mean_igd'])} & {_fmt(r['mean_spacing'])} & "
                    f"{_fmt(r['mean_n_evals'], 0)} \\\\"
                )
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}%")
            lines.append(r"}")

    lines.append(r"\section{Reproducibility}")
    lines.append(
        "Each experiment is defined by a YAML config (random seed, optimizer, problem, "
        "and budget). Per-seed metrics are aggregated in the comparison table; MOO runs "
        "also store Pareto objective vectors alongside each result directory."
    )
    lines.append(r"\end{document}")

    text = "\n".join(lines) + "\n"
    tex_path.write_text(text, encoding="utf-8")
    df.to_csv(snap_dir / "comparison_table.csv", index=False)
    single_agg.to_csv(snap_dir / "comparison_single_solution_means.csv", index=False)
    multi_agg.to_csv(snap_dir / "comparison_multi_solution_means.csv", index=False)
    return tex_path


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
    parser.add_argument("--log-dir", type=str, default="logs")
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

    root = _repo_root()
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))

    from evopinn.train.runner import run_experiment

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
        resolved_path = run_dir / "config_resolved.yaml"
        if not resolved_path.exists():
            return True
        old = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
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
        # Curated comparison set: gradient + representative EA + MOO on both PDEs
        names = [
            "burgers1d/soo/gd/adam/adam_seed0.yaml",
            "burgers1d/soo/gd/ngd/ngd_seed0.yaml",
            "burgers1d/soo/gd/ssbfgs/ssbfgs_seed0.yaml",
            "burgers1d/soo/ea/cmaes/cmaes_seed0.yaml",
            "burgers1d/soo/ea/openes/openes_seed0.yaml",
            "burgers1d/soo/ea/de/de_seed0.yaml",
            "burgers1d/soo/ea/ga/ga_seed0.yaml",
            "burgers1d/soo/ea/ga_sbxpm/ga_sbxpm_seed0.yaml",
            "burgers1d/soo/ea/pso/pso_seed0.yaml",
            "burgers1d/moo/ea/nsga2/nsga2_seed0.yaml",
            "burgers1d/moo/ea/nsga3/nsga3_seed0.yaml",
            "burgers1d/moo/ea/mopso/mopso_seed0.yaml",
            "allen_cahn1d/soo/gd/adam/adam_seed0.yaml",
            "allen_cahn1d/soo/gd/ngd/ngd_seed0.yaml",
            "allen_cahn1d/soo/ea/cmaes/cmaes_seed0.yaml",
            "allen_cahn1d/soo/ea/openes/openes_seed0.yaml",
            "allen_cahn1d/moo/ea/nsga2/nsga2_seed0.yaml",
            "allen_cahn1d/moo/ea/mopso/mopso_seed0.yaml",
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
    batch_log = batch_log_dir / f"batch_run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.log"
    failures: list[str] = []

    if not args.skip_run:
        with open(batch_log, "w", encoding="utf-8") as blog:
            blog.write(f"Batch start {datetime.now(timezone.utc).isoformat()}\n")
            for cfg_path in config_paths:
                rel = cfg_path.relative_to(configs_dir)
                blog.write(f"\n=== {rel.as_posix()} ===\n")
                blog.flush()
                print(f"Running {rel.as_posix()} ...")
                try:
                    metrics = run_experiment(
                        cfg_path,
                        log_dir=log_dir,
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
