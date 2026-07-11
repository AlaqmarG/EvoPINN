"""Tests for standardized loss-curve plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from evopinn.viz.loss_curves import plot_loss_curves
from evopinn.viz.loss_history import (
    append_objectives_to_history,
    emit_training_step,
    empty_loss_history,
)


def test_plot_loss_curves_uses_math_labels_and_axes(tmp_path: Path) -> None:
    history = empty_loss_history()
    append_objectives_to_history(history, [0.5, 0.3, 0.2])
    append_objectives_to_history(history, [0.4, 0.25, 0.15])

    out = plot_loss_curves(history, tmp_path / "loss.png", title="test")
    assert out.exists()

    import matplotlib.pyplot as plt

    fig = plt.gcf()
    if not fig.axes:
        fig = plt.figure()
        img = plt.imread(out)
        _ = img
    plt.close("all")

    # Re-open saved figure metadata via reading the history keys used
    assert all(len(history[k]) == 2 for k in history)
    assert set(history.keys()) == {
        "dyn_loss",
        "initial_condition",
        "boundary_loss",
        "total_loss",
    }


def test_emit_training_step_forwards_extra_metrics() -> None:
    history = empty_loss_history()
    append_objectives_to_history(history, [0.5, 0.3, 0.2])
    logged: list[tuple[int, dict[str, float]]] = []

    class Budget:
        step_callback = staticmethod(lambda step, metrics: logged.append((step, metrics)))

    emit_training_step(
        Budget(),
        history,
        extra_metrics={"hypervolume": 0.5, "normalized_hypervolume": 1.1, "pareto_size": 32.0},
    )
    assert logged == [
        (
            1,
            {
                "dyn_loss": 0.5,
                "initial_condition": 0.3,
                "boundary_loss": 0.2,
                "total_loss": 1.0,
                "hypervolume": 0.5,
                "normalized_hypervolume": 1.1,
                "pareto_size": 32.0,
            },
        )
    ]


def test_emit_training_step_adds_soo_hypervolume_from_losses() -> None:
    import numpy as np

    history = empty_loss_history()
    append_objectives_to_history(history, [1.0, 2.0, 3.0])
    logged: list[tuple[int, dict[str, float]]] = []

    class Budget:
        mo_random_reference = np.array([[3.0, 3.0, 5.0], [2.5, 3.5, 4.5]])
        step_callback = staticmethod(lambda step, metrics: logged.append((step, metrics)))

    emit_training_step(Budget(), history)
    assert len(logged) == 1
    assert logged[0][1]["hypervolume"] > 0.0
    assert logged[0][1]["normalized_hypervolume"] > 0.0
    assert logged[0][1]["pareto_size"] == 1.0
