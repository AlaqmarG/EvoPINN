"""Tests for Pareto / objective-space figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from evopinn.viz.objective_space import build_trajectory
from evopinn.viz.pareto_front import plot_objective_trajectory, plot_pareto_front


def test_plot_pareto_front_three_objectives(tmp_path: Path) -> None:
    F = np.array(
        [
            [1.0, 4.0, 4.0],
            [4.0, 1.0, 4.0],
            [2.5, 2.5, 2.0],
        ]
    )
    out = plot_pareto_front(F, tmp_path / "pareto.png", highlight_idx=2, title="test")
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_objective_trajectory(tmp_path: Path) -> None:
    fronts = [
        np.array([[3.0, 3.0, 3.0], [2.5, 3.5, 3.0]]),
        np.array([[2.0, 2.5, 2.5], [1.5, 2.0, 2.0]]),
        np.array([[1.0, 1.5, 1.5], [1.2, 1.2, 1.0]]),
    ]
    trajectory, steps = build_trajectory(fronts, stride=1)
    out = plot_objective_trajectory(
        trajectory,
        tmp_path / "traj.png",
        step_indices=steps,
        final_front=fronts[-1],
        title="trajectory",
    )
    assert out.exists()
    assert len(steps) == 3
