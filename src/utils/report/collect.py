"""Collect per-run metrics from a results tree into one comparison DataFrame."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.utils.paths import run_config_path


def recompute_knee_from_run(run_dir: Path) -> dict[str, Any] | None:
    """Rebuild knee single-solution metrics from saved Pareto artifacts."""
    import jax

    from src.metrics.knee_solution import evaluate_knee_solution

    f_path = run_dir / "pareto_F.npy"
    x_path = run_dir / "pareto_X.npy"
    cfg_path = run_config_path(run_dir)
    if not (f_path.exists() and x_path.exists() and cfg_path is not None):
        return None

    jax.config.update("jax_enable_x64", True)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    from src.objectives import PINNObjectives
    from src.problems.base import build_problem
    from src.train.runner import problem_config_from_dict

    seed = int(cfg.get("seed", 0))
    problem_name = cfg["problem"]["name"]
    key = jax.random.PRNGKey(seed)
    problem = build_problem(problem_name, problem_config_from_dict(cfg), key)
    fitness = PINNObjectives.from_problem(problem, freeze_batch=True)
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
    """Rows of MOO runs (MOO/BP-free, or MOO/BP gradient optimizers with mode == "moo")."""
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
    from src.metrics.pareto import (
        build_reference_front,
        hypervolume_nd,
        hypervolume_ref_point,
        inverted_generational_distance,
        normalized_hypervolume,
        spacing_metric,
    )
    from src.optimizers import is_moo
    from src.optimizers.taxonomy import objective_type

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
    from src.utils.report.tables import categorize_comparison_df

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
