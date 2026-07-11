"""Tests for plot caption helper."""

from __future__ import annotations

from evopinn.viz.plot_titles import experiment_plot_title


def test_experiment_plot_title_uses_display_names() -> None:
    title = experiment_plot_title("burgers1d", "nsga2", "Pareto front")
    assert title == "Burgers 1D / NSGA-II — Pareto front"
