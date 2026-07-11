"""Tests for optimizer taxonomy (SOO/MOO × GD/EA)."""

from evopinn.optimizers.taxonomy import (
    annotate_dataframe,
    objective_type,
    optimizer_display_name,
    paradigm,
    problem_display_name,
    taxonomy_label,
)


def test_soo_gd_adam():
    assert objective_type("adam") == "soo"
    assert paradigm("adam") == "gd"
    assert taxonomy_label("adam") == "SOO/GD"


def test_soo_ea_cmaes():
    assert objective_type("cmaes") == "soo"
    assert paradigm("cmaes") == "ea"
    assert taxonomy_label("cmaes") == "SOO/EA"


def test_moo_ea_nsga2():
    assert objective_type("nsga2") == "moo"
    assert paradigm("nsga2") == "ea"
    assert taxonomy_label("nsga2") == "MOO/EA"


def test_legacy_gradient_mode():
    assert paradigm("unknown_opt", mode="gradient") == "gd"
    assert objective_type("unknown_opt", mode="gradient") == "soo"
    assert taxonomy_label("unknown_opt", mode="gradient") == "SOO/GD"


def test_moo_gd_adam_taxonomy():
    assert objective_type("adam", mode="moo") == "moo"
    assert paradigm("adam", mode="moo") == "gd"
    assert taxonomy_label("adam", mode="moo") == "MOO/GD"


def test_display_names():
    assert optimizer_display_name("adam") == "Adam"
    assert optimizer_display_name("sgd") == "SGD"
    assert optimizer_display_name("sgd_nesterov") == "SGD (Nesterov)"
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
    assert list(out["taxonomy"]) == ["SOO/GD", "MOO/EA"]
