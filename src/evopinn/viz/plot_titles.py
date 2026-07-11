"""Consistent plot captions (canonical problem / method display names)."""

from __future__ import annotations

from evopinn.optimizers.taxonomy import optimizer_display_name, problem_display_name


def experiment_plot_title(problem: str, optimizer: str, subtitle: str) -> str:
    """``{Problem display} / {Method display} — {subtitle}``."""
    return f"{problem_display_name(problem)} / {optimizer_display_name(optimizer)} — {subtitle}"
