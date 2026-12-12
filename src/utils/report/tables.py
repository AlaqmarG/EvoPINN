"""Canonical ordering and categorization for aggregated comparison tables."""

from __future__ import annotations

import pandas as pd

# Mirrors scripts/generate_configs.py iteration order.
PROBLEM_ORDER: tuple[str, ...] = ("burgers1d", "allen_cahn1d")

OPTIMIZER_ORDER: tuple[str, ...] = (
    "adam",
    "sgd",
    "sgd_nesterov",
    "lbfgs",
    "ngd",
    "ssbfgs",
    "cmaes",
    "openes",
    "de",
    "ga",
    "ga_sbxpm",
    "pso",
    "nsga2",
    "nsga3",
    "mopso",
)

OBJECTIVE_ORDER: tuple[str, ...] = ("soo", "moo")
PARADIGM_ORDER: tuple[str, ...] = ("bp", "bp_free")
TAXONOMY_ORDER: tuple[str, ...] = ("SOO/BP", "SOO/BP-free", "MOO/BP", "MOO/BP-free")

COMPARISON_COLUMN_ORDER: tuple[str, ...] = (
    "problem",
    "objective",
    "paradigm",
    "taxonomy",
    "optimizer",
    "seed",
    "run",
    "group",
    "mode",
    "n_evals",
    "wall_time_s",
    "residual_total",
    "dyn_loss",
    "ic_loss",
    "bc_loss",
    "relative_l2",
    "pareto_size",
    "hypervolume",
    "normalized_hypervolume",
    "spacing",
    "igd",
    "best_fitness",
    "single_solution_source",
    "run_dir",
    "log_path",
)


def _rank(values: tuple[str, ...], key: str) -> int:
    try:
        return values.index(key.lower().strip())
    except ValueError:
        return len(values)


def dedupe_comparison_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (problem, optimizer, mode, seed); prefer non-archive result dirs.

    ``mode`` separates gradient optimizers run as SOO/BP from their MOO/BP variants.
    """
    if df.empty:
        return df
    out = df.copy()
    out["_archive"] = out["run_dir"].astype(str).str.replace("\\", "/").str.contains("/archive/")
    out["_mode"] = out["mode"].fillna("soo").astype(str) if "mode" in out.columns else "soo"
    out = out.sort_values(
        ["problem", "optimizer", "_mode", "seed", "_archive"],
        ascending=[True, True, True, True, True],
    )
    out = out.drop_duplicates(subset=["problem", "optimizer", "_mode", "seed"], keep="first")
    return out.drop(columns=["_archive", "_mode"])


def sort_aggregated_by_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Sort aggregated report rows by canonical problem / optimizer order."""
    if df.empty or "optimizer" not in df.columns:
        return df
    out = df.copy()
    out["_problem_rank"] = out["problem"].astype(str).map(lambda p: _rank(PROBLEM_ORDER, p))
    out["_taxonomy_rank"] = (
        out["taxonomy"].astype(str).map(lambda t: _rank(TAXONOMY_ORDER, t))
        if "taxonomy" in out.columns
        else 0
    )
    out["_optimizer_rank"] = out["optimizer"].astype(str).map(lambda o: _rank(OPTIMIZER_ORDER, o))
    return out.sort_values(
        ["_problem_rank", "_taxonomy_rank", "_optimizer_rank"], kind="stable"
    ).drop(columns=["_problem_rank", "_taxonomy_rank", "_optimizer_rank"])


def categorize_comparison_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add taxonomy columns, dedupe runs, sort, and order columns for report tables."""
    if df.empty:
        return df

    from src.optimizers.taxonomy import annotate_dataframe

    out = annotate_dataframe(dedupe_comparison_runs(df))
    out["_problem_rank"] = out["problem"].astype(str).map(lambda p: _rank(PROBLEM_ORDER, p))
    out["_objective_rank"] = out["objective"].astype(str).map(lambda o: _rank(OBJECTIVE_ORDER, o))
    out["_paradigm_rank"] = out["paradigm"].astype(str).map(lambda p: _rank(PARADIGM_ORDER, p))
    out["_optimizer_rank"] = out["optimizer"].astype(str).map(lambda o: _rank(OPTIMIZER_ORDER, o))

    out = out.sort_values(
        ["_problem_rank", "_objective_rank", "_paradigm_rank", "_optimizer_rank", "seed"],
        kind="stable",
    ).drop(
        columns=["_problem_rank", "_objective_rank", "_paradigm_rank", "_optimizer_rank"],
    )

    cols = [c for c in COMPARISON_COLUMN_ORDER if c in out.columns]
    rest = [c for c in out.columns if c not in cols]
    return out[cols + rest]
