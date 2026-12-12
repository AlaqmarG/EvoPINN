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
- ``snapshot`` (R,): snapshot index of each row
- ``has_weights`` (S,): whether a snapshot's weights were saved
- ``params``: flat network weights of the rows of the snapshots with ``has_weights``,
  in order. The final snapshot always has them; with ``weights: false`` it is the
  only one.

The last snapshot is the run's final front (one row for SOO runs). Use
``load_front_history`` or ``load_final_front`` rather than the raw arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.pareto import nondominated_mask

DEFAULT_SNAPSHOTS = 10
HISTORY_FILE = "pareto_history.npz"


@dataclass
class FrontRecorder:
    every_evals: int
    save_weights: bool = True
    _next_evals: int = 0
    snapshots: list[tuple[int, int, np.ndarray, np.ndarray | None]] = field(default_factory=list)

    def due(self, evals: int) -> bool:
        return int(evals) >= self._next_evals

    def record(self, *, step: int, evals: int, F: Any, params: Any = None) -> None:
        """Store the non-dominated rows of ``F`` (and ``params``) if a snapshot is due."""
        if not self.due(evals):
            return
        self._append(step, evals, F, params)
        while self._next_evals <= int(evals):
            self._next_evals += max(1, int(self.every_evals))

    def finalize(self, *, step: int, evals: int, F: Any, params: Any) -> None:
        """Add the final front with its weights (always kept), replacing a snapshot
        taken at the same evaluation count."""
        if self.snapshots and self.snapshots[-1][1] == int(evals):
            self.snapshots.pop()
        self._append(step, evals, F, params, keep_weights=True)

    def _append(
        self, step: int, evals: int, F: Any, params: Any, *, keep_weights: bool | None = None
    ) -> None:
        F = np.asarray(F, dtype=float)
        if F.ndim == 1:
            F = F.reshape(1, -1)
        mask = nondominated_mask(F)
        params_keep = None
        keep = self.save_weights if keep_weights is None else keep_weights
        if keep and params is not None:
            params = np.asarray(params, dtype=float)
            params_keep = (params.reshape(1, -1) if params.ndim == 1 else params)[mask]
        self.snapshots.append((int(step), int(evals), F[mask], params_keep))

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
        has_weights = [s[3] is not None for s in self.snapshots]
        arrays["has_weights"] = np.asarray(has_weights, dtype=bool)
        if any(has_weights):
            arrays["params"] = np.concatenate([s[3] for s in self.snapshots if s[3] is not None], axis=0)
        np.savez_compressed(path, **arrays)


def front_recorder_from_config(config: dict[str, Any], total_evals: int) -> FrontRecorder:
    """Read ``front_snapshots: {every_evals, weights}`` (default: 10 snapshots, with weights)."""
    cfg = config.get("front_snapshots") or {}
    every = cfg.get("every_evals") or max(1, int(total_evals) // DEFAULT_SNAPSHOTS)
    return FrontRecorder(every_evals=int(every), save_weights=bool(cfg.get("weights", True)))


def front_snapshot_due(budget: Any, evals: int) -> bool:
    recorder = getattr(budget, "front_recorder", None)
    return recorder is not None and recorder.due(evals)


def record_front_snapshot(
    budget: Any, *, step: int, evals: int, F: Any, params: Any = None
) -> None:
    recorder = getattr(budget, "front_recorder", None)
    if recorder is not None:
        recorder.record(step=step, evals=evals, F=F, params=params)


def load_front_history(path: str | Path) -> list[dict[str, Any]]:
    """Snapshots as a list of ``{step, evals, F, params}`` dicts (params is None if not saved)."""
    data = np.load(path)
    has_weights = data["has_weights"]
    out = []
    x_start = 0
    for k, (step, evals) in enumerate(zip(data["step"], data["evals"])):
        rows = data["snapshot"] == k
        n = int(rows.sum())
        params = None
        if "params" in data and bool(has_weights[k]):
            params = data["params"][x_start : x_start + n]
            x_start += n
        out.append({"step": int(step), "evals": int(evals), "F": data["F"][rows], "params": params})
    return out


def load_final_front(run_dir: str | Path) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Final front ``(F, params)`` of a run, or None if it has no saved front.

    Reads ``pareto_history.npz``; older result folders used ``pareto_F.npy`` and
    ``pareto_X.npy``.
    """
    run_dir = Path(run_dir)
    history = run_dir / HISTORY_FILE
    if history.exists():
        final = load_front_history(history)[-1]
        return final["F"], final["params"]
    f_path, x_path = run_dir / "pareto_F.npy", run_dir / "pareto_X.npy"
    if f_path.exists():
        return np.load(f_path), (np.load(x_path) if x_path.exists() else None)
    return None
