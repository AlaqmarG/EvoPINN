"""Tests for plot titles."""

from __future__ import annotations

from src.utils.viz.plot_titles import problem_plot_title


def test_title_is_the_problem_name_with_a_real_en_dash() -> None:
    assert problem_plot_title("burgers1d") == "Burgers 1D"
    assert problem_plot_title("allen_cahn1d") == "Allen–Cahn 1D"
