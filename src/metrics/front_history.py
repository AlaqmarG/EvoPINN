"""Pareto-front snapshots during training, saved as ``pareto_history.npz``.

A snapshot is taken each time the step (generation) count reaches the next multiple
of ``every_steps`` (counting from 0, so the initial population is included), and the
runner adds the final one. Every family runs the same number of steps, so snapshots
of different methods line up.

Each snapshot holds the non-dominated members of the current population. For MOO runs
it also marks the Pareto archive (``in_archive``): at most ``archive_size`` of those
members, chosen by hypervolume contribution (``src.metrics.archive``). The archive is
what MOO runs are scored on; the optimizers never see it. SOO runs have no archive.

File layout (rows of all snapshots stacked; ``snapshot`` says which row belongs to
which snapshot):

- ``step`` (S,), ``evals`` (S,): when each snapshot was taken (evals = networks
  evaluated so far)
- ``F`` (R, n_obj): non-dominated objective vectors (L_pde, L_ic, L_bc)
- ``in_archive`` (R,): whether the row is in the Pareto archive
- ``snapshot`` (R,): snapshot index of each row
- ``has_weights`` (S,): whether a snapshot's weights were saved
- ``params``: flat network weights of the rows of the snapshots with ``has_weights``,
  in order. The final snapshot always has them; with ``weights: false`` it is the
  only one.

The last snapshot is the end of the run (one row for SOO runs). Use
``load_front_history`` or ``load_final_front`` rather than the raw arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.archive import hv_archive_mask
from src.metrics.pareto import nondominated_mask

DEFAULT_SNAPSHOTS = 10
HISTORY_FILE = "pareto_history.npz"


@dataclass
class Snapshot:
    step: int
    evals: int
    F: np.ndarray
    in_archive: np.ndarray
    params: np.ndarray | None


@dataclass
class FrontRecorder:
    every_steps: int
    save_weights: bool = True
    archive_size: int | None = None  # None: no archive (SOO)
    nadir: np.ndarray | None = None
    _next_step: int = 0
    snapshots: list[Snapshot] = field(default_factory=list)

    def due(self, step: int) -> bool:
        return int(step) >= self._next_step

    def archive_mask(self, F: Any) -> np.ndarray:
        """Archive members among the rows of ``F`` (all False without an archive)."""
        F = np.asarray(F, dtype=float).reshape(len(F), -1)
        if self.archive_size is None or self.nadir is None:
            return np.zeros(len(F), dtype=bool)
        return hv_archive_mask(F, self.nadir, int(self.archive_size))

    def record(self, *, step: int, evals: int, F: Any, params: Any = None) -> None:
        """Store the non-dominated rows of ``F`` (and ``params``) if a snapshot is due."""
        if not self.due(step):
            return
        self._append(step, evals, F, params)
        while self._next_step <= int(step):
            self._next_step += max(1, int(self.every_steps))

    def finalize(
        self,
        *,
        step: int,
        evals: int,
        F: Any,
        params: Any,
        in_archive: np.ndarray | None = None,
    ) -> None:
        """Add the end of the run with its weights (always kept), replacing a snapshot
        taken at the same step."""
        if self.snapshots and self.snapshots[-1].step == int(step):
            self.snapshots.pop()
        self._append(step, evals, F, params, keep_weights=True, in_archive=in_archive)

    def _append(
        self,
        step: int,
        evals: int,
        F: Any,
        params: Any,
        *,
        keep_weights: bool | None = None,
        in_archive: np.ndarray | None = None,
    ) -> None:
        F = np.asarray(F, dtype=float)
        if F.ndim == 1:
            F = F.reshape(1, -1)
        mask = nondominated_mask(F)
        archive = self.archive_mask(F) if in_archive is None else np.asarray(in_archive, bool)
        params_keep = None
        keep = self.save_weights if keep_weights is None else keep_weights
        if keep and params is not None:
            params = np.asarray(params, dtype=float)
            params_keep = (params.reshape(1, -1) if params.ndim == 1 else params)[mask]
        self.snapshots.append(Snapshot(int(step), int(evals), F[mask], archive[mask], params_keep))

    def save(self, path: str | Path) -> None:
        if not self.snapshots:
            return
        snaps = self.snapshots
        # Any: numpy's stub could match a key to ``allow_pickle: bool`` in savez.
        arrays: dict[str, Any] = {
            "step": np.asarray([s.step for s in snaps], dtype=np.int64),
            "evals": np.asarray([s.evals for s in snaps], dtype=np.int64),
            "F": np.concatenate([s.F for s in snaps], axis=0),
            "in_archive": np.concatenate([s.in_archive for s in snaps]),
            "snapshot": np.concatenate(
                [np.full(len(s.F), k, dtype=np.int64) for k, s in enumerate(snaps)]
            ),
            "has_weights": np.asarray([s.params is not None for s in snaps], dtype=bool),
        }
        if arrays["has_weights"].any():
            arrays["params"] = np.concatenate([s.params for s in snaps if s.params is not None])
        np.savez_compressed(path, **arrays)


def front_recorder_from_config(
    config: dict[str, Any],
    total_steps: int,
    *,
    archive_size: int | None = None,
    nadir: np.ndarray | None = None,
) -> FrontRecorder:
    """Read ``front_snapshots: {every_steps, weights}`` (default: 10 snapshots, with weights)."""
    cfg = config.get("front_snapshots") or {}
    every = cfg.get("every_steps") or max(1, int(total_steps) // DEFAULT_SNAPSHOTS)
    return FrontRecorder(
        every_steps=int(every),
        save_weights=bool(cfg.get("weights", True)),
        archive_size=archive_size,
        nadir=None if nadir is None else np.asarray(nadir, dtype=float).reshape(-1),
    )


def front_snapshot_due(budget: Any, step: int) -> bool:
    recorder = getattr(budget, "front_recorder", None)
    return recorder is not None and recorder.due(step)


def record_front_snapshot(
    budget: Any, *, step: int, evals: int, F: Any, params: Any = None
) -> None:
    recorder = getattr(budget, "front_recorder", None)
    if recorder is not None:
        recorder.record(step=step, evals=evals, F=F, params=params)


def load_front_history(path: str | Path) -> list[dict[str, Any]]:
    """Snapshots as ``{step, evals, F, in_archive, params}`` dicts (params None if not saved)."""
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
        in_archive = data["in_archive"][rows] if "in_archive" in data else np.zeros(n, bool)
        out.append(
            {
                "step": int(step),
                "evals": int(evals),
                "F": data["F"][rows],
                "in_archive": in_archive,
                "params": params,
            }
        )
    return out


def load_final_front(
    run_dir: str | Path, *, archive: bool = True
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Final front ``(F, params)`` of a run, or None if it has no saved front.

    With ``archive`` (default), MOO runs return only their Pareto archive, the set they
    are scored on; SOO runs (no archive) return their single solution. Reads
    ``pareto_history.npz``; older result folders used ``pareto_F.npy``/``pareto_X.npy``.
    """
    run_dir = Path(run_dir)
    history = run_dir / HISTORY_FILE
    if history.exists():
        final = load_front_history(history)[-1]
        F, params = final["F"], final["params"]
        if archive and final["in_archive"].any():
            rows = final["in_archive"]
            return F[rows], (None if params is None else params[rows])
        return F, params
    f_path, x_path = run_dir / "pareto_F.npy", run_dir / "pareto_X.npy"
    if f_path.exists():
        return np.load(f_path), (np.load(x_path) if x_path.exists() else None)
    return None
