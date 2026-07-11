"""Aggregate metrics across result folders and optionally write a LaTeX report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments.run_suite import collect_metrics, write_latex_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare EvoPINN experiment results")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--out", type=str, default=None, help="Optional CSV export path")
    parser.add_argument("--latex", action="store_true", help="Write LaTeX report")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = root / results_dir
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = root / reports_dir

    df = collect_metrics(results_dir)
    if df.empty:
        print(f"No metrics.json found under {results_dir}")
        return 1

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Wrote {out}")

    if args.latex or not args.out:
        tex = write_latex_report(
            df[~df["run"].astype(str).str.startswith("smoke_")].copy() if "run" in df else df,
            reports_dir,
            title=r"EvoPINN: PINN Optimizer Comparison",
        )
        print(f"Wrote LaTeX report: {tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
