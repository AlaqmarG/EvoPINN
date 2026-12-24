"""Median relative L2 error and test loss of the sampling study, one row per setting.

python -m scripts.summarize_sampling_study [results/sampling_tuned] [out.csv]
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/sampling_tuned")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else root / "summary.csv")
    runs = defaultdict(list)
    for f in root.glob("*/points*/*/*/*/metrics.json"):
        problem, points, sampling, method = f.parts[-6:-2]
        m = json.loads(f.read_text())
        runs[problem, points[6:], sampling, method].append(
            (m["relative_l2"], m["residuals"]["total"], m["test"]["total"])
        )
    rows = [
        {
            "problem": p,
            "points": n,
            "sampling": s,
            "method": meth,
            "runs": len(v),
            "relative_l2": statistics.median(r[0] for r in v),
            "train_loss": statistics.median(r[1] for r in v),
            "test_loss": statistics.median(r[2] for r in v),
        }
        for (p, n, s, meth), v in sorted(runs.items())
    ]
    if not rows:
        sys.exit(f"no metrics.json under {root}")
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            f"{r['problem']:24} {r['points']:>5} {r['sampling']:11} {r['method']:10} "
            f"n={r['runs']:<3} L2={r['relative_l2']:.3g}  train={r['train_loss']:.3g}  "
            f"test={r['test_loss']:.3g}"
        )
    print(f"{sum(r['runs'] for r in rows)} runs, written to {out}")


if __name__ == "__main__":
    main()
