"""Held-out evaluation: losses on collocation points the optimizer never saw.

``residual_on_grid`` draws its batch from the training generator, so its losses reuse
training points. Here the problem is built again with another key and larger sizes. The
key is fixed, so every method and seed is scored on the same points, and it is not
used for training. The training generator is never touched.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from src.problems.base import ProblemConfig, build_problem

# Training keys are ``PRNGKey(seed)`` with small seeds; this one is far from them.
HELDOUT_SEED = 1_234_567_891
MIN_DOMAIN = 4096
MIN_BOUNDARY = 1024
MIN_INITIAL = 1024
SCALE = 4


@dataclass(frozen=True)
class HeldoutConfig:
    """Sizes and key of the held-out point set. ``None`` sizes follow the training sizes."""

    n_domain: int | None = None
    n_boundary: int | None = None
    n_initial: int | None = None
    seed: int = HELDOUT_SEED

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> HeldoutConfig:
        cfg = cfg or {}
        return cls(
            n_domain=cfg.get("n_domain"),
            n_boundary=cfg.get("n_boundary"),
            n_initial=cfg.get("n_initial"),
            seed=int(cfg.get("seed", HELDOUT_SEED)),
        )


def _round_up(n: int, multiple: int) -> int:
    return -(-int(n) // multiple) * multiple


def heldout_problem_config(
    train: ProblemConfig, cfg: HeldoutConfig | None = None
) -> ProblemConfig:
    """Config for the held-out build: more points, and batch sizes left at their defaults.

    The defaults of every problem use the whole point set in one batch, so the held-out
    losses cover all points. Boundary sizes are rounded up to a multiple of 4 (the
    most any problem needs).
    """
    cfg = cfg or HeldoutConfig()
    n_dom = cfg.n_domain or max(MIN_DOMAIN, SCALE * train.n_domain)
    n_bnd = cfg.n_boundary or max(MIN_BOUNDARY, SCALE * train.n_boundary)
    n_ini = cfg.n_initial or max(MIN_INITIAL, SCALE * train.n_initial)
    return dataclasses.replace(
        train,
        n_domain=int(n_dom),
        n_boundary=_round_up(n_bnd, 4),
        n_initial=int(n_ini),
        domain_batch_size=None,
        border_batch_size=None,
        initial_batch_size=None,
    )


def heldout_key(cfg: HeldoutConfig | None = None) -> jax.Array:
    return jax.random.PRNGKey((cfg or HeldoutConfig()).seed)


_BATCH_CACHE: dict[Any, Any] = {}


def heldout_batch(
    name: str, train: ProblemConfig, cfg: HeldoutConfig | None = None
) -> Any:
    """Held-out collocation batch of problem ``name``.

    Depends only on the problem, its settings (``extra``, sizes) and the held-out key,
    not on the training seed, so it is the same for every method and seed. Cached.
    """
    cfg = cfg or HeldoutConfig()
    hcfg = heldout_problem_config(train, cfg)
    cache_key = (
        name,
        hcfg.n_domain,
        hcfg.n_boundary,
        hcfg.n_initial,
        hcfg.tmax,
        repr(sorted(hcfg.extra.items())),
        cfg.seed,
    )
    if cache_key not in _BATCH_CACHE:
        bundle = build_problem(name, hcfg, heldout_key(cfg))
        _, batch = bundle.data.get_batch()
        _check_full_batch(bundle.data, batch, hcfg)
        _BATCH_CACHE[cache_key] = batch
    return _BATCH_CACHE[cache_key]


def _check_full_batch(data: Any, batch: Any, hcfg: ProblemConfig) -> None:
    """Fail loudly if the batch holds fewer interior points than were drawn."""
    got = int(batch.domain_batch.shape[0])
    if got != hcfg.n_domain:
        raise ValueError(
            f"held-out batch has {got} interior points, expected {hcfg.n_domain}"
        )


def _n_rows(a: Any) -> int:
    return 0 if a is None else int(a.shape[0])


def _term_sum(v: Any) -> float:
    if v is None:
        return 0.0
    if isinstance(v, tuple):
        return float(sum(np.asarray(x).sum() for x in v))
    return float(np.asarray(v).sum())


def heldout_losses(
    problem: Any, params: Any, cfg: HeldoutConfig | None = None
) -> dict[str, Any]:
    """Held-out ``pde``/``ic``/``bc``/``total`` losses of ``params`` on ``problem``.

    Uses the problem's loss with the held-out batch. ``problem.data`` and its random
    state are not touched, so training is unaffected. Stationary problems have no
    initial condition, so ``ic`` is 0. The sizes used are recorded under ``n_*``
    (``n_border`` counts points per facet).
    """
    cfg = cfg or HeldoutConfig()
    batch = heldout_batch(problem.name, problem.config, cfg)
    total, terms = problem.loss.evaluate(params, batch=batch)
    return {
        "pde": _term_sum(getattr(terms, "dyn_loss", None)),
        "ic": _term_sum(getattr(terms, "initial_condition", None)),
        "bc": _term_sum(getattr(terms, "boundary_loss", None)),
        "total": float(total),
        "n_domain": int(batch.domain_batch.shape[0]),
        "n_border": _n_rows(getattr(batch, "border_batch", None)),
        "n_initial": _n_rows(getattr(batch, "initial_batch", None)),
        "seed": cfg.seed,
    }
