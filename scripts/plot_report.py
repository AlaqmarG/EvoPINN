"""Plot final-metric comparisons from a report's ``comparison_table.csv``.

Works without the ``results/`` tree: it only needs the per-seed CSV that
``scripts.compare`` writes into each report folder.

    python -m scripts.plot_report                      # latest report
    python -m scripts.plot_report --report reports/2026-07-11/17-27-21

Writes ``fig_<metric>.pdf`` next to the CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAXONOMY_ORDER = ["SOO/GD", "SOO/EA", "MOO/GD", "MOO/EA"]
PROBLEM_TITLES = {"burgers1d": "Burgers 1D", "allen_cahn1d": "Allen-Cahn 1D"}

METRICS = {
    # column: (axis label, log-scale)
    "relative_l2": ("Relative L2 error (lower is better)", False),
    "residual_total": ("Total residual loss (lower is better)", True),
    "normalized_hypervolume": ("Normalized hypervolume (higher is better)", False),
    "wall_time_s": ("Wall time [s]", True),
}


def latest_report(root: Path) -> Path:
    csvs = sorted(root.glob("*/*/comparison_table.csv"))
    if not csvs:
        raise SystemExit(f"No comparison_table.csv under {root}")
    return csvs[-1].parent


def plot_metric(df: pd.DataFrame, metric: str, out: Path) -> Path:
    label, log = METRICS[metric]
    problems = [p for p in PROBLEM_TITLES if p in set(df["problem"])]
    problems += sorted(set(df["problem"]) - set(problems))

    # Rows grouped by taxonomy, then optimizer name; shared across panels.
    rows = (
        df[["taxonomy", "optimizer"]]
        .drop_duplicates()
        .assign(t=lambda d: d["taxonomy"].map({t: i for i, t in enumerate(TAXONOMY_ORDER)}))
        .sort_values(["t", "optimizer"])
    )
    keys = list(zip(rows["taxonomy"], rows["optimizer"]))
    ypos = {k: i for i, k in enumerate(keys)}
    colors = {t: f"C{i}" for i, t in enumerate(TAXONOMY_ORDER)}

    fig, axes = plt.subplots(
        1, len(problems), figsize=(3.3 * len(problems), 0.22 * len(keys) + 1.2),
        sharey=True, squeeze=False,
    )
    rng = np.random.default_rng(0)
    for ax, problem in zip(axes[0], problems):
        sub = df[df["problem"] == problem]
        for (tax, opt), g in sub.groupby(["taxonomy", "optimizer"]):
            v = g[metric].astype(float).to_numpy()
            v = v[np.isfinite(v) & ((v > 0) if log else True)]
            if v.size == 0:
                continue
            y = ypos[(tax, opt)]
            c = colors.get(tax, "gray")
            ax.scatter(v, y + rng.uniform(-0.15, 0.15, v.size), s=8, color=c, alpha=0.5)
            ax.scatter(np.median(v), y, s=30, color=c, edgecolors="k", linewidths=0.8, zorder=3)
        if not np.isfinite(sub[metric].astype(float)).any():
            ax.text(0.5, 0.5, f"no {metric} data", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            ax.set_xticks([])
        elif log:
            ax.set_xscale("log")
        ax.set_title(PROBLEM_TITLES.get(problem, problem))
        ax.set_xlabel(label)
        ax.grid(True, axis="x", alpha=0.3)

    ax0 = axes[0][0]
    ax0.set_yticks(range(len(keys)))
    ax0.set_yticklabels([f"{opt} ({tax})" for tax, opt in keys])
    ax0.set_ylim(len(keys) - 0.5, -0.5)

    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[t], label=t)
               for t in TAXONOMY_ORDER if t in set(df["taxonomy"])]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="gray", markeredgecolor="k",
                              markersize=8, label="median over seeds"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / f"fig_{metric}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", type=Path, help="Report folder with comparison_table.csv")
    ap.add_argument("--reports-root", type=Path, default=Path("reports"))
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRICS))
    args = ap.parse_args()

    report = args.report or latest_report(args.reports_root)
    df = pd.read_csv(report / "comparison_table.csv")
    for m in args.metrics:
        print(plot_metric(df, m, report))


if __name__ == "__main__":
    main()
