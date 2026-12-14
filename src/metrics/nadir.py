"""Fixed nadir point per problem and network architecture.

The nadir scales the objectives for NHV: ``HV(F / nadir, ref=(1, 1, 1))``. It is the
per-objective maximum of ``(L_pde, L_ic, L_bc)`` over default-initialized networks.
It is computed once per (problem, width, depth) with a fixed key, stored in
``configs/nadir.json``, and shared by every seed and method, so NHV values are on one
scale. Compute missing entries with ``python scripts/compute_nadir.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np

NADIR_FILE = Path(__file__).resolve().parents[2] / "configs" / "nadir.json"
NADIR_SAMPLES = 100
NADIR_KEY_SEED = 0


def nadir_entry_key(problem: str, width: int, depth: int) -> str:
    return f"{problem}/width{int(width)}_depth{int(depth)}"


def read_nadir_table(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else NADIR_FILE
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_nadir_table(table: dict[str, Any], path: str | Path | None = None) -> Path:
    p = Path(path) if path is not None else NADIR_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(sorted(table.items())), f, indent=2)
        f.write("\n")
    return p


def load_nadir(
    problem: str, width: int, depth: int, path: str | Path | None = None
) -> np.ndarray:
    """Stored nadir ``(L_pde, L_ic, L_bc)`` for this problem and architecture."""
    key = nadir_entry_key(problem, width, depth)
    table = read_nadir_table(path)
    if key not in table:
        raise KeyError(
            f"No stored nadir for {key} in {path or NADIR_FILE}; "
            "run: python scripts/compute_nadir.py"
        )
    return np.asarray(table[key]["nadir"], dtype=float)


def compute_nadir(
    problem_name: str,
    pcfg: Any,
    *,
    n_samples: int = NADIR_SAMPLES,
    key_seed: int = NADIR_KEY_SEED,
) -> np.ndarray:
    """Nadir from ``n_samples`` random networks, with fixed collocation points and key."""
    from src.metrics.pareto import nadir_point, sample_random_network_objectives
    from src.objectives import PINNObjectives
    from src.problems.base import build_problem

    jax.config.update("jax_enable_x64", True)  # runs use float64
    problem_key, net_key = jax.random.split(jax.random.PRNGKey(int(key_seed)))
    problem = build_problem(problem_name, pcfg, problem_key)
    fitness = PINNObjectives.from_problem(problem, freeze_batch=True)
    samples = sample_random_network_objectives(fitness, net_key, n_samples=n_samples)
    return nadir_point(samples)
