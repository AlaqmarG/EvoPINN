"""Tests for optimizer taxonomy (SOO/MOO × BP/BP-free)."""

from src.optimizers.taxonomy import (
    annotate_dataframe,
    objective_type,
    optimizer_display_name,
    paradigm,
    problem_display_name,
    taxonomy_label,
)


def test_soo_bp_adam():
    assert objective_type("adam") == "soo"
    assert paradigm("adam") == "bp"
    assert taxonomy_label("adam") == "SOO/BP"


def test_soo_bp_free_cmaes():
    assert objective_type("cmaes") == "soo"
    assert paradigm("cmaes") == "bp_free"
    assert taxonomy_label("cmaes") == "SOO/BP-free"


def test_moo_bp_free_nsga2():
    assert objective_type("nsga2") == "moo"
    assert paradigm("nsga2") == "bp_free"
    assert taxonomy_label("nsga2") == "MOO/BP-free"


def test_legacy_gradient_mode():
    assert paradigm("unknown_opt", mode="gradient") == "bp"
    assert objective_type("unknown_opt", mode="gradient") == "soo"
    assert taxonomy_label("unknown_opt", mode="gradient") == "SOO/BP"


def test_display_names():
    assert optimizer_display_name("adam") == "Adam"
    assert optimizer_display_name("ssbfgs") == "ssBFGS"
    assert optimizer_display_name("cmaes") == "CMA-ES"
    assert optimizer_display_name("nsga2") == "NSGA-II"
    assert optimizer_display_name("mopso") == "MOPSO-CD"
    assert problem_display_name("burgers1d") == "Burgers 1D"
    assert problem_display_name("allen_cahn1d") == "Allen--Cahn 1D"


    import pandas as pd

    df = pd.DataFrame(
        [
            {"optimizer": "adam", "mode": "soo"},
            {"optimizer": "nsga2", "mode": "moo"},
        ]
    )
    out = annotate_dataframe(df)
    assert list(out["taxonomy"]) == ["SOO/BP", "MOO/BP-free"]


def test_legacy_gd_ea_labels_map_to_bp():
    from src.optimizers.taxonomy import canonical_taxonomy_label

    assert canonical_taxonomy_label("SOO/GD") == "SOO/BP"
    assert canonical_taxonomy_label("MOO/EA") == "MOO/BP-free"
    assert canonical_taxonomy_label("SOO/BP-free") == "SOO/BP-free"
