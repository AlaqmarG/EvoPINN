"""1-D inviscid Burgers equation, scored against its entropy solution."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from src.problems.base import ProblemBundle, ProblemConfig
from src.problems.burgers1d import Burgers1D


def inviscid_burgers_exact(t_x: jnp.ndarray, n_bisect: int = 60) -> jnp.ndarray:
    r"""Entropy solution of u_t + u u_x = 0, u(0, x) = -sin(pi x), for t <= 1.

    For x > 0, u(t, x) = -sin(pi xi) where xi is the largest root in [0, 1] of
    ``xi - t sin(pi xi) = x``. The solution is odd in x. From t = 1/pi on it has a
    stationary shock at x = 0. ``t_x`` has shape ``(..., 2)`` and the result ``(..., 1)``.
    """
    t, x = t_x[..., 0:1], t_x[..., 1:2]
    r = jnp.abs(x)
    # h(xi) = xi - t sin(pi xi) grows on [lo, 1], h(lo) <= r and h(1) = 1 >= r.
    pt = jnp.maximum(jnp.pi * t, 1.0)
    lo = jnp.arccos(1.0 / pt) / jnp.pi
    hi = jnp.ones_like(lo)

    def halve(_, ends):
        lo, hi = ends
        mid = 0.5 * (lo + hi)
        above = mid - t * jnp.sin(jnp.pi * mid) > r
        return jnp.where(above, lo, mid), jnp.where(above, mid, hi)

    lo, hi = jax.lax.fori_loop(0, n_bisect, halve, (lo, hi))
    return -jnp.sign(x) * jnp.sin(jnp.pi * 0.5 * (lo + hi))


class InviscidBurgers1D(Burgers1D):
    """Inviscid Burgers: u_t + u u_x = nu u_xx on [0,1] x [-1,1], u(0,x) = -sin(pi x).

    Same equation, points and boundary values as ``burgers1d``, but ``config.extra["nu"]``
    (default 0) is an added viscosity, not part of the problem: whatever ``nu`` is, the
    reference is the entropy solution for nu = 0. Coutinho et al. 2023 (Eq. 21).
    """

    name = "inviscid_burgers1d"

    def reference(self, nu: float, tmax: float):
        """The entropy solution for nu = 0, whatever the added viscosity is."""
        return inviscid_burgers_exact

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        if not 0.0 < float(config.tmax) <= 1.0:
            raise ValueError("the entropy solution is written for 0 < tmax <= 1")
        viscous = replace(config, extra={"nu": 0.0, **config.extra})
        bundle = super().build(viscous, key)
        return replace(bundle, config=config)
