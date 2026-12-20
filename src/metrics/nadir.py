"""Fixed nadir point per problem and network architecture.

The nadir scales the objectives for NHV: ``HV(F / nadir, ref=(1, ..., 1))``. It is the
per-objective maximum, over default-initialized networks, of the problem's objectives
(``(L_pde, L_ic, L_bc)`` for an evolution problem, ``(L_pde, L_bc)`` for a steady one,
``(L_pde, L_tc)`` for a terminal-value one). Each entry lists their labels.
It is computed once per problem and network (width, depth, weight init, input scaling,
precision) with a fixed key, stored in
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


def nadir_entry_key(
    problem: str,
    width: int,
    depth: int,
    weight_init: str = "default",
    scale_inputs: bool = False,
    dtype: str = "float64",
) -> str:
    """``<problem>/width<W>_depth<D>``, plus ``_xavier``, ``_scaled`` and ``_float32`` for
    those options."""
    key = f"{problem}/width{int(width)}_depth{int(depth)}"
    if weight_init != "default":
        key += f"_{weight_init}"
    if scale_inputs:
        key += "_scaled"
    return key + ("" if dtype == "float64" else f"_{dtype}")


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


def objective_labels(problem: str) -> list[str]:
    """Labels of a registered problem's objectives, as nadir entries list them."""
    from src.problems import PROBLEM_REGISTRY

    return [o.label for o in PROBLEM_REGISTRY[problem].objectives]


def load_nadir(
    problem: str,
    width: int,
    depth: int,
    path: str | Path | None = None,
    *,
    labels: list[str] | None = None,
    weight_init: str = "default",
    scale_inputs: bool = False,
    dtype: str = "float64",
) -> np.ndarray:
    """Stored nadir of this problem's objectives for this architecture.

    With ``labels``, the entry must be for those objectives (an entry made before the
    problem changed its objectives is refused).
    """
    key = nadir_entry_key(problem, width, depth, weight_init, scale_inputs, dtype)
    table = read_nadir_table(path)
    if key not in table:
        raise KeyError(
            f"No stored nadir for {key} in {path or NADIR_FILE}; "
            "run: python scripts/compute_nadir.py"
        )
    entry = table[key]
    nadir = np.asarray(entry["nadir"], dtype=float)
    stored = list(entry["objectives"])
    if labels is not None and (list(labels) != stored or nadir.size != len(stored)):
        raise ValueError(
            f"The stored nadir for {key} is for objectives {stored}, the problem has "
            f"{list(labels)}; run: python scripts/compute_nadir.py --force"
        )
    return nadir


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
    from src.problems.base import build_problem, precision

    jax.config.update("jax_enable_x64", True)
    with precision(pcfg.dtype):  # as the runs compute
        problem_key, net_key = jax.random.split(jax.random.PRNGKey(int(key_seed)))
        problem = build_problem(problem_name, pcfg, problem_key)
        fitness = PINNObjectives.from_problem(problem, freeze_batch=True)
        samples = sample_random_network_objectives(fitness, net_key, n_samples=n_samples)
        return nadir_point(samples)
