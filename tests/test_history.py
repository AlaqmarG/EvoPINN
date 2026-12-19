"""Tests for per-step loss history and its streaming to the logger."""

from __future__ import annotations

import numpy as np
import pytest

from src.train.history import (
    append_objectives_to_history,
    append_terms_to_history,
    emit_training_step,
    empty_loss_history,
    history_objective_keys,
    objective_keys_of,
)

EVOLUTION = ("dyn_loss", "initial_condition", "boundary_loss")


def test_emit_training_step_forwards_extra_metrics() -> None:
    history = empty_loss_history(EVOLUTION)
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
    history = empty_loss_history(EVOLUTION)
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


def test_metrics_are_logged_every_log_every_steps():
    from src.optimizers.base import Budget
    from src.train.history import log_step_due

    budget = Budget(max_steps=64_000)
    budget.step_callback = lambda step, metrics: None
    assert budget.resolved_log_every() == 64  # about 1,000 logged steps per run
    logged = [s for s in range(1, 64_001) if log_step_due(budget, s)]
    assert logged[:3] == [1, 64, 128] and len(logged) == 1001
    assert not log_step_due(Budget(max_steps=10), 1)  # nothing to log without a callback


def test_history_has_the_problems_objectives_in_order() -> None:
    history = empty_loss_history(("dyn_loss", "terminal_condition"))
    assert list(history) == ["dyn_loss", "terminal_condition", "total_loss"]
    append_objectives_to_history(history, [0.25, 0.5])
    assert history == {"dyn_loss": [0.25], "terminal_condition": [0.5], "total_loss": [0.75]}
    with pytest.raises(ValueError, match="objective values"):
        append_objectives_to_history(history, [1.0, 2.0, 3.0])
    append_terms_to_history(history, {"dyn_loss": 1.0, "terminal_condition": 2.0, "total": 9.0})
    assert history["total_loss"][-1] == 9.0
    assert history_objective_keys(history) == ["dyn_loss", "terminal_condition"]


def test_soo_hypervolume_of_a_two_objective_problem() -> None:
    history = empty_loss_history(("dyn_loss", "boundary_loss"))
    append_objectives_to_history(history, [1.0, 1.0])
    logged = []

    class Budget:
        mo_random_reference = np.array([[2.0, 4.0]])
        step_callback = staticmethod(lambda step, metrics: logged.append(metrics))

    emit_training_step(Budget(), history)
    # Normalized: (1 - 1/2) * (1 - 1/4) in two dimensions.
    assert logged[0]["normalized_hypervolume"] == pytest.approx(0.375)
    assert "initial_condition" not in logged[0]


def test_objective_keys_of_plain_functions() -> None:
    class Named:
        objective_names = ("dyn_loss", "boundary_loss")

    class Unnamed:
        def n_objectives(self):
            return 2

    assert objective_keys_of(Named()) == ("dyn_loss", "boundary_loss")
    assert objective_keys_of(Unnamed()) == ("f0", "f1")
    assert objective_keys_of(lambda x: x) == ()
    assert list(empty_loss_history(())) == ["total_loss"]
