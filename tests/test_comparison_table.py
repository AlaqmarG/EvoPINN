"""Tests for comparison.csv categorization."""

from __future__ import annotations

import pandas as pd

from experiments.comparison_table import categorize_comparison_df, dedupe_comparison_runs


def test_dedupe_prefers_non_archive() -> None:
    df = pd.DataFrame(
        [
            {
                "problem": "burgers1d",
                "optimizer": "nsga2",
                "seed": 0,
                "run_dir": "results/archive/burgers1d/moo/ea/nsga2/nsga2_seed0",
            },
            {
                "problem": "burgers1d",
                "optimizer": "nsga2",
                "seed": 0,
                "run_dir": "results/burgers1d/moo/ea/nsga2/nsga2_seed0",
            },
        ]
    )
    out = dedupe_comparison_runs(df)
    assert len(out) == 1
    assert "archive" not in out.iloc[0]["run_dir"]


def test_categorize_sorts_by_taxonomy() -> None:
    df = pd.DataFrame(
        [
            {
                "run": "b_nsga2",
                "run_dir": "results/burgers1d/moo/ea/nsga2/nsga2_seed0",
                "problem": "burgers1d",
                "optimizer": "nsga2",
                "seed": 0,
                "mode": "moo",
                "n_evals": 6400,
            },
            {
                "run": "b_adam",
                "run_dir": "results/burgers1d/soo/gd/adam/adam_seed0",
                "problem": "burgers1d",
                "optimizer": "adam",
                "seed": 0,
                "mode": "soo",
                "n_evals": 6400,
            },
        ]
    )
    out = categorize_comparison_df(df)
    assert list(out["optimizer"]) == ["adam", "nsga2"]
    assert list(out.columns[:5]) == ["problem", "objective", "paradigm", "taxonomy", "optimizer"]
    assert out.iloc[0]["taxonomy"] == "SOO/GD"
    assert out.iloc[1]["taxonomy"] == "MOO/EA"
