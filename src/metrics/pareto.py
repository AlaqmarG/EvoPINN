"""Pareto-front utilities for MOO PINN training."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np


def nondominated_mask(F: np.ndarray) -> np.ndarray:
    """Boolean mask of the rows of ``F`` that no other row dominates (minimization)."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    keep = np.ones(len(F), dtype=bool)
    for i, p in enumerate(F):
        for j, q in enumerate(F):
            if i != j and np.all(q <= p) and np.any(q < p):
                keep[i] = False
                break
    return keep


def nondominated_front(F: np.ndarray) -> np.ndarray:
    """Return non-dominated points from objective matrix ``F``."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return F.reshape(0, F.shape[1] if F.ndim == 2 else 0)
    if F.ndim == 1:
        return F.reshape(1, -1)
    return F[nondominated_mask(F)]


def build_reference_front(fronts: list[np.ndarray]) -> np.ndarray:
    """Union of candidate fronts, reduced to a single reference Pareto set."""
    nonempty = [np.asarray(f, dtype=float) for f in fronts if np.asarray(f).size]
    if not nonempty:
        return np.empty((0, 0), dtype=float)
    stacked = np.vstack(nonempty)
    return nondominated_front(stacked)


def pick_compromise(F: np.ndarray) -> int:
    """Index minimizing sum of min-max normalized objectives."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        return 0
    f_min = F.min(axis=0)
    f_max = F.max(axis=0)
    denom = np.where(f_max - f_min < 1e-12, 1.0, f_max - f_min)
    scores = ((F - f_min) / denom).sum(axis=1)
    return int(np.argmin(scores))


def _normalize_front(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    f_min = F.min(axis=0)
    f_max = F.max(axis=0)
    denom = np.where(f_max - f_min < 1e-12, 1.0, f_max - f_min)
    return (F - f_min) / denom


def _point_line_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    norm = float(np.linalg.norm(ab))
    if norm < 1e-12:
        return float(np.linalg.norm(p - a))
    if p.shape[0] == 2:
        return float(abs(np.cross(ab, p - a)) / norm)
    return float(np.linalg.norm(np.cross(ab, p - a)) / norm)


def pick_min_total(F: np.ndarray) -> int:
    """Index minimizing ``L_total = L_pde + L_ic + L_bc`` on the objective matrix."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return 0
    if F.ndim == 1:
        return 0
    return int(np.argmin(F.sum(axis=1)))


def pick_knee_point(F: np.ndarray) -> int:
    """Index of the knee point on a Pareto front (max distance to extreme chord)."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return 0
    if F.ndim == 1:
        return 0
    nd = nondominated_front(F)
    if nd.shape[0] <= 1:
        return int(np.argmin(np.linalg.norm(F - F.min(axis=0), axis=1)))
    Fn = _normalize_front(nd)
    # Anchor extremes on distinct objectives.
    anchors = [int(np.argmin(Fn[:, j])) for j in range(Fn.shape[1])]
    anchors = list(dict.fromkeys(anchors))
    if len(anchors) == 1 and Fn.shape[1] > 1:
        anchors.append(int(np.argmax(Fn[:, 0])))
    i_a, i_b = anchors[0], anchors[-1] if len(anchors) > 1 else anchors[0]
    a, b = Fn[i_a], Fn[i_b]
    dists = [_point_line_distance(p, a, b) for p in Fn]
    knee_local = int(np.argmax(dists))
    knee_obj = nd[knee_local]
    matches = np.where(np.all(np.isclose(F, knee_obj, rtol=1e-9, atol=1e-12), axis=1))[0]
    return int(matches[0]) if matches.size else knee_local


def hypervolume_2d_approx(F: np.ndarray, ref: np.ndarray | None = None) -> float:
    """Simple 2-D hypervolume for the first two objectives (diagnostic)."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    F2 = F[:, :2]
    if ref is None:
        ref = F2.max(axis=0) * 1.1 + 1e-6
    # nondominated sort (simple)
    keep = []
    for i, p in enumerate(F2):
        dominated = False
        for j, q in enumerate(F2):
            if i == j:
                continue
            if np.all(q <= p) and np.any(q < p):
                dominated = True
                break
        if not dominated:
            keep.append(p)
    pts = np.array(keep)
    pts = pts[np.argsort(pts[:, 0])]
    hv = 0.0
    prev_f1 = ref[0]
    for f1, f2 in pts[::-1]:
        width = prev_f1 - f1
        height = ref[1] - f2
        if width > 0 and height > 0:
            hv += width * height
        prev_f1 = f1
    return float(hv)


def relative_hypervolume(F: np.ndarray) -> float:
    """Hypervolume normalized by reference box volume (first 2 objs)."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    ref = F[:, :2].max(axis=0) * 1.1 + 1e-6
    box = float(np.prod(ref - F[:, :2].min(axis=0) + 1e-12))
    hv = hypervolume_2d_approx(F, ref=ref)
    return float(hv / (box + 1e-12))


def hypervolume_nd(F: np.ndarray, ref_point: np.ndarray | None = None) -> float:
    """Hypervolume over all objectives (3-D for PINN MOO: PDE, IC, BC)."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return float("nan")
    if F.ndim == 1:
        F = F.reshape(1, -1)
    nd = nondominated_front(F)
    if ref_point is None:
        ref_point = nd.max(axis=0) * 1.1 + 1e-6
    ref_point = np.asarray(ref_point, dtype=float)
    from pymoo.indicators.hv import HV

    return _indicator(HV(ref_point=ref_point).do(nd))


DEFAULT_RANDOM_REFERENCE_SAMPLES = 16
UNIT_HV_REFERENCE = 1.0


def sample_random_network_objectives(
    fitness: Any,
    key: jax.Array,
    *,
    n_samples: int = DEFAULT_RANDOM_REFERENCE_SAMPLES,
) -> np.ndarray:
    """The problem's objectives for networks initialized like the problem's own."""
    from src.networks.mlp import create_pinn_mlp
    from src.networks.params import flatten_params

    n_samples = max(1, int(n_samples))
    cfg = fitness.problem.config
    keys = jax.random.split(key, n_samples)
    rows: list[np.ndarray] = []
    for k in keys:
        _, init_nn_params = create_pinn_mlp(
            k,
            eq_type="PDENonStatio",
            in_size=int(getattr(fitness.problem, "in_size", 2)),
            width=int(cfg.width),
            depth=int(cfg.depth),
            out_size=1,
            weight_init=cfg.weight_init,
        )
        flat, _ = flatten_params(init_nn_params)
        rows.append(np.asarray(fitness.loss_vector(flat), dtype=float))
    return np.stack(rows, axis=0)


def nadir_point(F: np.ndarray) -> np.ndarray:
    """Per-objective max (nadir) over a set of objective vectors."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        raise ValueError("cannot compute nadir from empty objectives")
    if F.ndim == 1:
        F = F.reshape(1, -1)
    return F.max(axis=0)


def normalize_objectives_by_nadir(
    F: np.ndarray,
    nadir: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale objectives by the nadir so each nadir coordinate maps to ``1.0``."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    n = np.maximum(np.asarray(nadir, dtype=float).reshape(1, -1), eps)
    return F / n


def hypervolume_ref_point(
    *objective_sets: np.ndarray,
    margin: float = 1.1,
    eps: float = 1e-6,
) -> np.ndarray:
    """Shared dominating reference corner for hypervolume (minimization)."""
    rows: list[np.ndarray] = []
    for F in objective_sets:
        arr = np.asarray(F, dtype=float)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rows.append(arr)
    if not rows:
        raise ValueError("need at least one objective matrix for hypervolume ref point")
    stacked = np.vstack(rows)
    return stacked.max(axis=0) * float(margin) + float(eps)


def _unit_hypervolume_ref(n_obj: int, *, hv_ref: float = UNIT_HV_REFERENCE) -> np.ndarray:
    """Reference corner for nadir-normalized hypervolume (``1.0`` per objective)."""
    return np.full(int(n_obj), float(hv_ref))


def normalized_hypervolume(
    F: np.ndarray,
    random_objectives: np.ndarray,
    *,
    hv_ref: float = UNIT_HV_REFERENCE,
) -> float:
    """Nadir-normalized hypervolume: ``HV(front / nadir_random, ref=1)``."""
    F = np.asarray(F, dtype=float)
    random_F = np.asarray(random_objectives, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if random_F.ndim == 1:
        random_F = random_F.reshape(1, -1)
    nadir = nadir_point(random_F)
    F_norm = normalize_objectives_by_nadir(F, nadir)
    ref_point = _unit_hypervolume_ref(F_norm.shape[1], hv_ref=hv_ref)
    return float(hypervolume_nd(F_norm, ref_point=ref_point))


def mo_front_metrics(
    F: np.ndarray,
    random_objectives: np.ndarray,
) -> dict[str, float]:
    """Front-quality metrics for a Pareto set or a SOO 1-point front."""
    F = np.asarray(F, dtype=float)
    random_F = np.asarray(random_objectives, dtype=float)
    if F.size == 0:
        return {}
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if random_F.ndim == 1:
        random_F = random_F.reshape(1, -1)
    hv_ref_point = hypervolume_ref_point(F, random_F)
    out = {
        "pareto_size": float(F.shape[0]),
        "hypervolume": hypervolume_nd(F, ref_point=hv_ref_point),
        "normalized_hypervolume": normalized_hypervolume(F, random_F),
        "spacing": spacing_metric(F),
    }
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float))}


def inverted_generational_distance(F: np.ndarray, reference: np.ndarray) -> float:
    """IGD of front ``F`` w.r.t. reference Pareto set (lower is better)."""
    F = np.asarray(F, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if F.size == 0 or reference.size == 0:
        return float("nan")
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if reference.ndim == 1:
        reference = reference.reshape(1, -1)
    from pymoo.indicators.igd import IGD

    return _indicator(IGD(reference).do(F))


def spacing_metric(F: np.ndarray) -> float:
    """Spacing indicator on the non-dominated front (lower is better)."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return float("nan")
    if F.ndim == 1:
        F = F.reshape(1, -1)
    nd = nondominated_front(F)
    if nd.shape[0] < 2:
        return 0.0
    from pymoo.indicators.spacing import SpacingIndicator

    return _indicator(SpacingIndicator().do(nd))


def _indicator(value: float | None) -> float:
    """A pymoo indicator value as a float (pymoo returns None when it has nothing to score)."""
    return float("nan") if value is None else float(value)
