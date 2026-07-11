"""Tests for LaTeX report aggregation helpers."""

from __future__ import annotations

import pandas as pd
import numpy as np

from experiments.run_suite import (
    _aggregate_multi_solution,
    _aggregate_single_solution,
    _enrich_front_metrics,
    write_latex_report,
)


def test_aggregate_tables_and_latex(tmp_path):
    df = pd.DataFrame(
        [
            {
                "objective": "soo",
                "problem": "burgers1d",
                "optimizer": "adam",
                "seed": 0,
                "n_evals": 100,
                "residual_total": 0.5,
                "relative_l2": 0.8,
                "dyn_loss": 0.1,
                "ic_loss": 0.2,
                "bc_loss": 0.2,
            },
            {
                "objective": "soo",
                "problem": "burgers1d",
                "optimizer": "adam",
                "seed": 1,
                "n_evals": 110,
                "residual_total": 0.4,
                "relative_l2": 0.7,
                "dyn_loss": 0.09,
                "ic_loss": 0.19,
                "bc_loss": 0.18,
            },
            {
                "objective": "moo",
                "problem": "burgers1d",
                "optimizer": "nsga2",
                "seed": 0,
                "run": "burgers1d_nsga2_seed0",
                "pareto_size": 10,
                "hypervolume": 2.0,
                "normalized_hypervolume": 1.2,
                "igd": 0.1,
                "spacing": 0.05,
                "residual_total": 1.0,
                "relative_l2": 0.9,
                "n_evals": 500,
            },
        ]
    )
    moo_dir = tmp_path / "burgers1d_nsga2_seed0"
    moo_dir.mkdir(parents=True)
    np.save(
        moo_dir / "pareto_F.npy",
        np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.25]], dtype=float),
    )
    df.loc[df["optimizer"] == "nsga2", "run_dir"] = str(moo_dir)
    from evopinn.metrics.pareto import (
        build_reference_front,
        hypervolume_nd,
        hypervolume_ref_point,
        inverted_generational_distance,
        normalized_hypervolume,
        spacing_metric,
    )
    from evopinn.optimizers import is_moo

    df["run"] = df.apply(
        lambda r: r.get("run") or f"{r['problem']}_{r['optimizer']}_seed{r['seed']}",
        axis=1,
    )
    df = _enrich_front_metrics(
        df,
        tmp_path,
        build_reference_front,
        hypervolume_nd,
        hypervolume_ref_point,
        normalized_hypervolume,
        inverted_generational_distance,
        spacing_metric,
        is_moo,
    )
    single = _aggregate_single_solution(df)
    multi = _aggregate_multi_solution(df)
    assert len(single) == 2
    assert single.iloc[0]["n_seeds"] == 2 or single.iloc[1]["n_seeds"] == 2
    assert len(multi) == 2
    adam_multi = multi.loc[multi["optimizer"] == "adam"].iloc[0]
    assert adam_multi["mean_pareto_size"] == 1.0
    assert not pd.isna(adam_multi["mean_hypervolume"])
    assert not pd.isna(adam_multi["mean_igd"])
    tex = write_latex_report(df, tmp_path, title="Test Report")
    text = tex.read_text(encoding="utf-8")
    assert "Single-solution comparison" in text
    assert "Multi-solution comparison" in text
    assert "NHV" in text
    assert "Rel.\\ HV" not in text
    assert "min" in text.lower() and "total" in text.lower()
