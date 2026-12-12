"""Plot titles: the problem's display name."""

from __future__ import annotations

from src.optimizers.taxonomy import problem_display_name


def problem_plot_title(problem: str) -> str:
    """Problem display name for a figure, e.g. ``Burgers 1D`` or ``Allen–Cahn 1D``.

    Display names use LaTeX's ``--`` for an en dash; matplotlib needs the character.
    """
    return problem_display_name(problem).replace("--", "–")
