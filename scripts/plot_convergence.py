"""Convergence plots (loss / NHV vs. function evaluations) from W&B training histories.

The first run downloads the per-step ``*/train`` metrics of every run listed in the
report's ``comparison_table.csv`` and caches them (log-resampled) as
``convergence_history.csv`` in the report folder. Later runs read the cache.

    python -m scripts.plot_convergence                       # latest report
    python -m scripts.plot_convergence --report reports/2026-07-11/17-27-21
    python -m scripts.plot_convergence --refresh              # re-download

Writes ``fig_convergence_total_loss.pdf`` and ``fig_convergence_nhv.pdf``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAXONOMY_ORDER = ["SOO/BP", "SOO/BP-free", "MOO/BP", "MOO/BP-free"]
PROBLEM_TITLES = {"burgers1d": "Burgers 1D", "allen_cahn1d": "Allen-Cahn 1D"}


def latest_report(root: Path) -> Path:
    """Most recent report folder (reports/<date>/<time>) that has a comparison_table.csv."""
    csvs = sorted(root.glob("*/*/comparison_table.csv"))
    if not csvs:
        raise SystemExit(f"No comparison_table.csv under {root}")
    return csvs[-1].parent


def _load_taxonomy():
    """Load ``src/optimizers/taxonomy.py`` alone (the package import needs JAX)."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "src/optimizers/taxonomy.py"
    spec = importlib.util.spec_from_file_location("_taxonomy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_taxonomy = _load_taxonomy()
optimizer_display_name = _taxonomy.optimizer_display_name
canonical_taxonomy_label = _taxonomy.canonical_taxonomy_label

# The first MOO/BP runs were logged to a separate W&B project.
WANDB_PROJECTS = ("rasa_research/EvoPINN", "rasa_research/EvoPINNacle")
# Optimizers whose results are considered invalid and must not be plotted.
EXCLUDED_OPTIMIZERS = {"mopso"}
# Kept in the report tables but not drawn (diverged or stopped early in most runs).
HIDDEN_IN_PLOTS = {"ssbfgs"}
BP_OPTIMIZERS = {"adam", "sgd", "sgd_nesterov", "lbfgs", "ngd", "ssbfgs"}
CACHE_NAME = "convergence_history.csv"
N_GRID = 400
def _hold_last(v: np.ndarray) -> np.ndarray:
    """Logged value at each step; after a run stops early, keep its last value."""
    return pd.Series(v).ffill().to_numpy()


METRICS = {
    # cache column: (W&B key, per-step transform). Values are as logged: the current
    # iterate for BP, the best member of the current generation for BP-free.
    "total_loss": ("total_loss/train", _hold_last),
    "nhv": ("norm_hypervolume/train", _hold_last),
}


LOSS_TERM_KEYS = ("dyn_loss/train", "initial_condition_loss/train", "boundary_loss/train")


def _single_point_nhv(h: pd.DataFrame, nadir_json) -> np.ndarray | None:
    """NHV of the logged solution, for runs that did not log it (SOO/BP-free).

    For a single point f = (L_pde, L_ic, L_bc), ``normalized_hypervolume`` reduces to
    prod_i max(0, 1 - f_i / nadir_i) with the run's nadir from ``comparison_table.csv``.
    """
    import json

    if not all(k in h for k in LOSS_TERM_KEYS) or not isinstance(nadir_json, str):
        return None
    nadir = np.maximum(np.asarray(json.loads(nadir_json), dtype=float), 1e-12)
    F = h[list(LOSS_TERM_KEYS)].to_numpy(dtype=float)
    return np.prod(np.clip(1.0 - F / nadir, 0.0, None), axis=1)


def _run_meta(r, meta: pd.DataFrame, seeds: set[int]) -> dict | None:
    """Problem/taxonomy/optimizer/seed for a W&B run, or None to skip it."""
    if r.name in meta.index:
        m = meta.loc[r.name]
        return {c: m[c] for c in ("problem", "taxonomy", "optimizer", "seed")}
    # SOO gradient runs (e.g. Adam) that are on W&B but not in the report table.
    cfg = r.config
    opt = cfg.get("optimizer_resolved") or (cfg.get("optimizer") or {}).get("name")
    problem = (cfg.get("problem") or {}).get("name")
    seed = cfg.get("seed")
    if seed is None and r.name.rsplit("_seed", 1)[-1].isdigit():
        seed = int(r.name.rsplit("_seed", 1)[-1])
    if cfg.get("mode") != "soo":
        return None
    if (opt in BP_OPTIMIZERS and problem and seed in seeds and not r.name.endswith(f"_moo_seed{seed}")
            and r.name == f"{problem}_{opt}_seed{seed}"):
        return {"problem": problem, "taxonomy": "SOO/BP", "optimizer": opt, "seed": seed}
    return None


def fetch_history(report: Path) -> pd.DataFrame:
    """Download histories from W&B; return curves on a log grid of evals."""
    import wandb

    table = pd.read_csv(report / "comparison_table.csv")
    table["taxonomy"] = table["taxonomy"].map(canonical_taxonomy_label)
    meta = table.drop_duplicates("run").set_index("run")
    seeds = {int(s) for s in table["seed"]}
    api = wandb.Api(timeout=120)
    latest: dict[str, tuple] = {}
    for project in WANDB_PROJECTS:
        for r in api.runs(project):
            if r.state != "finished":
                continue
            m = _run_meta(r, meta, seeds)
            if m is None or m["optimizer"] in EXCLUDED_OPTIMIZERS:
                continue
            if r.name not in latest or r.created_at > latest[r.name][0].created_at:
                latest[r.name] = (r, m)
    wanted = {n for n in meta.index if meta.loc[n, "optimizer"] not in EXCLUDED_OPTIMIZERS}
    missing = sorted(wanted - set(latest))
    if missing:
        print(f"Not on W&B ({len(missing)} runs, skipped): {', '.join(missing)}")

    frames = []
    for name, (r, m) in sorted(latest.items()):
        keys = [k for k, _ in METRICS.values()] + list(LOSS_TERM_KEYS)
        h = pd.DataFrame(list(r.scan_history(keys=None, page_size=10000)))
        h = h[["_step"] + [k for k in keys if k in h]].sort_values("_step")
        nhv_key = METRICS["nhv"][0]
        if (nhv_key not in h or h[nhv_key].isna().all()) and name in meta.index:
            nhv = _single_point_nhv(h, meta.loc[name].get("nadir_objectives"))
            if nhv is not None:
                h[nhv_key] = nhv
        # Evaluations per logged step: 1 for single-network BP, population size for
        # population methods (BP-free and MOO/BP). Derived from the run's own totals.
        max_evals = (r.config.get("budget") or {}).get("max_evals") or h["_step"].max()
        per_step = max(1, round(max_evals / h["_step"].max()))
        evals = h["_step"].to_numpy(dtype=float) * per_step
        # Runs that stop early (e.g. ssBFGS line-search breakdown) are padded with
        # total_loss == 0.0 up to the step budget; treat those steps as missing.
        padded = (h["total_loss/train"] == 0).to_numpy() if "total_loss/train" in h else None
        if padded is not None and padded.any():
            print(f"  {name}: stopped at step {int(h['_step'][~padded].max())}, "
                  f"{int(padded.sum())} padded steps ignored")
        grid = np.unique(np.geomspace(evals.min(), evals.max(), N_GRID).round())
        idx = np.clip(np.searchsorted(evals, grid, side="right") - 1, 0, len(evals) - 1)
        out = pd.DataFrame({"evals": grid})
        for col, (key, transform) in METRICS.items():
            if key in h and h[key].notna().any():
                v = h[key].to_numpy(dtype=float)
                v = np.where(np.isfinite(v), v, np.nan)
                if padded is not None:
                    v = np.where(padded, np.nan, v)
                out[col] = transform(v)[idx]
        for c in ("problem", "taxonomy", "optimizer", "seed"):
            out[c] = m[c]
        out["run"] = name
        frames.append(out)
        print(f"fetched {name}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(report / CACHE_NAME, index=False)
    return df


def _seed_band(g: pd.DataFrame, col: str, grid: np.ndarray):
    """Mean over seeds and min--max band, on a common log grid of evaluations."""
    curves = []
    for _, run in g.groupby("run"):
        run = run.dropna(subset=[col])
        if run.empty:
            continue
        y = np.interp(np.log(grid), np.log(run["evals"]), run[col], left=np.nan, right=np.nan)
        curves.append(y)
    if not curves:
        return None
    c = np.vstack(curves)
    with warnings.catch_warnings():  # grid points before a BP-free run's first generation
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(c, 0), np.nanmin(c, 0), np.nanmax(c, 0)


def plot_convergence(df: pd.DataFrame, col: str, ylabel: str, log_y: bool, out: Path) -> Path:
    """Grid with one row per problem (shared y-range) and one column per taxonomy."""
    df = df.dropna(subset=[col])
    problems = [p for p in PROBLEM_TITLES if p in set(df["problem"])]
    taxa = [t for t in TAXONOMY_ORDER if t in set(df["taxonomy"])]
    fig, axes = plt.subplots(len(problems), len(taxa), figsize=(2.2 * len(taxa), 2.2 * len(problems)),
                             sharex=True, sharey="row", squeeze=False)
    max_evals = df["evals"].max()
    grid = np.linspace(1, max_evals, 600)
    pad = 0.03 * max_evals
    for j, tax in enumerate(taxa):
        # One color per optimizer within a column (family), so both problems match.
        col_opts = sorted(df.loc[df["taxonomy"] == tax, "optimizer"].unique())
        colors = {opt: f"C{k}" for k, opt in enumerate(col_opts)}
        for i, problem in enumerate(problems):
            ax = axes[i][j]
            sub = df[(df["problem"] == problem) & (df["taxonomy"] == tax)]
            for opt, g in sub.groupby("optimizer"):
                res = _seed_band(g, col, grid)
                if res is None:
                    continue
                mean, lo, hi = res
                ax.plot(grid, mean, color=colors[opt], lw=1.5, label=optimizer_display_name(opt))
                ax.fill_between(grid, lo, hi, color=colors[opt], alpha=0.15, lw=0)
            if sub.empty:
                ax.text(0.5, 0.5, "no runs", transform=ax.transAxes, ha="center", va="center",
                        color="gray")
            ax.set_xlim(-pad, max_evals + pad)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
            if log_y:
                ax.set_yscale("log")
            ax.grid(True, which="major", alpha=0.3)
            if i == 0:
                ax.set_title(tax)
            if i == len(problems) - 1:
                ax.set_xlabel("Function evaluations")
            if j == 0:
                ax.set_ylabel(f"{PROBLEM_TITLES.get(problem, problem)}\n{ylabel}")
        # One legend per family, all in the first (Burgers) row.
        handles = [plt.Line2D([], [], color=colors[o], lw=2.5, label=optimizer_display_name(o))
                   for o in col_opts]
        axes[0][j].legend(handles=handles, fontsize=8, loc="best", handlelength=1.2,
                              labelspacing=0.3, framealpha=0.8, edgecolor="none")
    fig.tight_layout()
    path = out / f"fig_convergence_{col}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", type=Path, help="Report folder with comparison_table.csv")
    ap.add_argument("--reports-root", type=Path, default=Path("reports"))
    ap.add_argument("--refresh", action="store_true", help="Re-download histories from W&B")
    args = ap.parse_args()

    report = args.report or latest_report(args.reports_root)
    cache = report / CACHE_NAME
    df = pd.read_csv(cache) if cache.exists() and not args.refresh else fetch_history(report)
    df["taxonomy"] = df["taxonomy"].map(canonical_taxonomy_label)
    df = df[~df["optimizer"].isin(EXCLUDED_OPTIMIZERS | HIDDEN_IN_PLOTS)]
    print(plot_convergence(df, "total_loss", "Avg. loss", True, report))
    print(plot_convergence(df, "nhv", "Avg. NHV", False, report))


if __name__ == "__main__":
    main()
