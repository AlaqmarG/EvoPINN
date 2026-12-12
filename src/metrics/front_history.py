"""Pareto-front snapshots during training, saved as ``pareto_history.npz``.

A snapshot is taken each time the evaluation count reaches the next multiple of
``every_evals`` (counting from 0, so the initial front is included), and the
runner adds the final front. Snapshots are taken at evaluation counts, not step
counts, so methods with different evaluations per step (one network vs a
population) are captured at the same budget points.

File layout (rows of all snapshots stacked; ``snapshot`` says which row belongs
to which snapshot):

- ``step`` (S,), ``evals`` (S,): when each snapshot was taken
- ``F`` (R, n_obj): non-dominated objective vectors (L_pde, L_ic, L_bc)
- ``X`` (R, d): the matching flat network weights (absent if weights are off)
- ``snapshot`` (R,): snapshot index of each row

Front ``k``: ``F[snapshot == k]``; the last snapshot equals ``pareto_F.npy``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.pareto import nondominated_mask

DEFAULT_SNAPSHOTS = 10


@dataclass
class FrontRecorder:
    every_evals: int
    save_weights: bool = True
    _next_evals: int = 0
    snapshots: list[tuple[int, int, np.ndarray, np.ndarray | None]] = field(default_factory=list)

    def due(self, evals: int) -> bool:
        return int(evals) >= self._next_evals

    def record(self, *, step: int, evals: int, F: Any, X: Any = None) -> None:
        """Store the non-dominated rows of ``F`` (and ``X``) if a snapshot is due."""
        if not self.due(evals):
            return
        self._append(step, evals, F, X)
        while self._next_evals <= int(evals):
            self._next_evals += max(1, int(self.every_evals))

    def finalize(self, *, step: int, evals: int, F: Any, X: Any = None) -> None:
        """Add the final front, replacing a snapshot taken at the same evaluation count."""
        if self.snapshots and self.snapshots[-1][1] == int(evals):
            self.snapshots.pop()
        self._append(step, evals, F, X)

    def _append(self, step: int, evals: int, F: Any, X: Any) -> None:
        F = np.asarray(F, dtype=float)
        if F.ndim == 1:
            F = F.reshape(1, -1)
        mask = nondominated_mask(F)
        X_keep = None
        if self.save_weights and X is not None:
            X = np.asarray(X, dtype=float)
            X_keep = (X.reshape(1, -1) if X.ndim == 1 else X)[mask]
        self.snapshots.append((int(step), int(evals), F[mask], X_keep))

    def save(self, path: str | Path) -> None:
        if not self.snapshots:
            return
        arrays: dict[str, np.ndarray] = {
            "step": np.asarray([s[0] for s in self.snapshots], dtype=np.int64),
            "evals": np.asarray([s[1] for s in self.snapshots], dtype=np.int64),
            "F": np.concatenate([s[2] for s in self.snapshots], axis=0),
            "snapshot": np.concatenate(
                [np.full(len(s[2]), k, dtype=np.int64) for k, s in enumerate(self.snapshots)]
            ),
        }
        if self.save_weights and all(s[3] is not None for s in self.snapshots):
            arrays["X"] = np.concatenate([s[3] for s in self.snapshots], axis=0)
        np.savez_compressed(path, **arrays)


def front_recorder_from_config(config: dict[str, Any], total_evals: int) -> FrontRecorder:
    """Read ``front_snapshots: {every_evals, weights}`` (default: 10 snapshots, with weights)."""
    cfg = config.get("front_snapshots") or {}
    every = cfg.get("every_evals") or max(1, int(total_evals) // DEFAULT_SNAPSHOTS)
    return FrontRecorder(every_evals=int(every), save_weights=bool(cfg.get("weights", True)))


def front_snapshot_due(budget: Any, evals: int) -> bool:
    recorder = getattr(budget, "front_recorder", None)
    return recorder is not None and recorder.due(evals)


def record_front_snapshot(budget: Any, *, step: int, evals: int, F: Any, X: Any = None) -> None:
    recorder = getattr(budget, "front_recorder", None)
    if recorder is not None:
        recorder.record(step=step, evals=evals, F=F, X=X)


def load_front_history(path: str | Path) -> list[dict[str, Any]]:
    """Snapshots as a list of ``{step, evals, F, X}`` dicts (X is None if not saved)."""
    data = np.load(path)
    out = []
    for k, (step, evals) in enumerate(zip(data["step"], data["evals"])):
        rows = data["snapshot"] == k
        out.append(
            {
                "step": int(step),
                "evals": int(evals),
                "F": data["F"][rows],
                "X": data["X"][rows] if "X" in data else None,
            }
        )
    return out
