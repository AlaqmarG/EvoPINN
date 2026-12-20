"""Test losses: losses on collocation points the optimizer never saw.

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
TEST_SEED = 1_234_567_891
MIN_DOMAIN = 4096
MIN_BOUNDARY = 1024
MIN_INITIAL = 1024
SCALE = 4


@dataclass(frozen=True)
class TestSetConfig:
    """Sizes and key of the test point set. ``None`` sizes follow the training sizes."""

    __test__ = False  # not a pytest test class

    n_domain: int | None = None
    n_boundary: int | None = None
    n_initial: int | None = None
    seed: int = TEST_SEED

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> TestSetConfig:
        cfg = cfg or {}
        return cls(
            n_domain=cfg.get("n_domain"),
            n_boundary=cfg.get("n_boundary"),
            n_initial=cfg.get("n_initial"),
            seed=int(cfg.get("seed", TEST_SEED)),
        )


def _round_up(n: int, multiple: int) -> int:
    return -(-int(n) // multiple) * multiple


def config_for_test_set(
    train: ProblemConfig, cfg: TestSetConfig | None = None
) -> ProblemConfig:
    """Config for the test build: more points, drawn uniformly whatever the training
    ``sampling``, and batch sizes left at their defaults.

    The defaults of every problem use the whole point set in one batch, so the test
    losses cover all points. Boundary sizes are rounded up to a multiple of 4 (the
    most any problem needs).
    """
    cfg = cfg or TestSetConfig()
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
        sampling=None,
    )


def key_for_test_set(cfg: TestSetConfig | None = None) -> jax.Array:
    return jax.random.PRNGKey((cfg or TestSetConfig()).seed)


_BATCH_CACHE: dict[Any, Any] = {}


def batch_for_test_set(
    name: str, train: ProblemConfig, cfg: TestSetConfig | None = None
) -> Any:
    """Test collocation batch of problem ``name``.

    Depends only on the problem, its settings (``extra``, sizes) and the test key,
    not on the training seed, so it is the same for every method and seed. Cached.
    """
    cfg = cfg or TestSetConfig()
    hcfg = config_for_test_set(train, cfg)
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
        bundle = build_problem(name, hcfg, key_for_test_set(cfg))
        _, batch = bundle.data.get_batch()
        _check_full_batch(bundle.data, batch, hcfg)
        _BATCH_CACHE[cache_key] = batch
    return _BATCH_CACHE[cache_key]


def _check_full_batch(data: Any, batch: Any, hcfg: ProblemConfig) -> None:
    """Fail loudly if the batch holds fewer interior points than were drawn."""
    got = int(batch.domain_batch.shape[0])
    if got != hcfg.n_domain:
        raise ValueError(
            f"test batch has {got} interior points, expected {hcfg.n_domain}"
        )


def _n_rows(a: Any) -> int:
    return 0 if a is None else int(a.shape[0])


def _term_sum(v: Any) -> float:
    if v is None:
        return 0.0
    if isinstance(v, tuple):
        return float(sum(np.asarray(x).sum() for x in v))
    return float(np.asarray(v).sum())


def losses_on_test_set(
    problem: Any, params: Any, cfg: TestSetConfig | None = None
) -> dict[str, Any]:
    """Test loss of each objective of ``problem`` (named by its ``short`` name, e.g.
    ``pde``, ``ic``, ``bc``) and the ``total``, for ``params``.

    Uses the problem's loss with the test batch. ``problem.data`` and its random
    state are not touched, so training is unaffected. The sizes used are recorded under
    ``n_*`` (``n_border`` counts points per facet).
    """
    cfg = cfg or TestSetConfig()
    batch = batch_for_test_set(problem.name, problem.config, cfg)
    total, terms = problem.loss.evaluate(params, batch=batch)
    return {
        **{o.short: _term_sum(getattr(terms, o.term, None)) for o in problem.objectives},
        "total": float(total),
        "n_domain": int(batch.domain_batch.shape[0]),
        "n_border": _n_rows(getattr(batch, "border_batch", None)),
        "n_initial": _n_rows(getattr(batch, "initial_batch", None)),
        "seed": cfg.seed,
    }
