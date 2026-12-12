"""Aggregate comparison tables and write the LaTeX report."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.utils.report.specs import (
    L_BC,
    L_IC,
    L_PDE,
    L_TOTAL,
    L_VECTOR,
    problem_setup_section,
    training_objectives_section,
)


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
    from src.optimizers.taxonomy import optimizer_display_name

    return _tex_escape(optimizer_display_name(optimizer))


def _problem_name(problem: str) -> str:
    from src.optimizers.taxonomy import problem_display_name

    return _tex_escape(problem_display_name(problem))


def _agg_keys(df: pd.DataFrame) -> list[str]:
    """Aggregate per taxonomy too, so SOO/BP and MOO/BP runs of one optimizer stay apart."""
    return ["problem", "taxonomy", "optimizer"] if "taxonomy" in df.columns else ["problem", "optimizer"]


def _method_label(row: pd.Series) -> str:
    """Table label; MOO/BP rows get a "(MOO)" suffix to tell them from SOO/BP."""
    label = _method_name(row["optimizer"])
    if str(row.get("taxonomy", "")) == "MOO/BP":
        label += " (MOO)"
    return label


def _aggregate_single_solution(df: pd.DataFrame) -> pd.DataFrame:
    from src.utils.report.tables import sort_aggregated_by_taxonomy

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
    from src.utils.report.tables import sort_aggregated_by_taxonomy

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
    from src.utils.paths import report_snapshot_dir

    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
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
    lines.append(r"\date{" + datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC") + r"}")
    lines.append(r"\begin{document}")
    lines.append(r"\maketitle")
    lines.append(r"\section{Overview}")
    lines.append(
        "This report compares all PINN training methods in two views: a "
        "\\textbf{single-solution comparison} (one representative solution per method; "
        "MOO methods use the Pareto member with minimum $\\mathcal{L}_{\\mathrm{total}}$) and a "
        "\\textbf{multi-solution comparison} (Pareto-front quality metrics for MOO methods; "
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
