"""Numerical reference for the 1-D Allen-Cahn problem.

The equation is u_t - eps^2 u_xx + 5 u^3 - 5 u = 0 on [-1, 1] with
u(0, x) = x^2 cos(pi x) and u(t, -1) = u(t, 1) = -1.

Two independent solvers live here, used by the tests to check each other:

* ``solve_chebyshev``: Chebyshev collocation in space, Radau in time.
* ``solve_fd``: 4th-order finite differences on a fine uniform grid, BDF in time.

The reference comes from the Chebyshev solver. The first run that needs it solves the
equation (a few seconds) and saves an ``.npz`` file that git ignores: Chebyshev series
coefficients at uniformly spaced times, with the time derivative at each snapshot.
``AllenCahnReference`` evaluates it at any point: Clenshaw summation in x and cubic Hermite
interpolation in t. Both are smooth in x and t, so the reference can be differentiated
with jax.

After changing ``EPS`` or ``TMAX``, rebuild the file with::

    python -m src.problems._reference
"""

from __future__ import annotations

import sys
import uuid
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

DATA_FILE = Path(__file__).parent / "data" / "allen_cahn_reference.npz"

EPS = 0.01
TMAX = 1.0
# Defaults for the stored file: Chebyshev degree and number of time snapshots.
N_CHEB = 1024
N_TIME = 129


def cheb_nodes(n: int) -> np.ndarray:
    """Chebyshev-Gauss-Lobatto nodes cos(pi j / n), j = 0..n (from +1 to -1)."""
    return np.cos(np.pi * np.arange(n + 1) / n)


def cheb_diff(n: int) -> np.ndarray:
    """First-derivative matrix on the Chebyshev nodes (Trefethen, program 6)."""
    x = cheb_nodes(n)
    c = np.ones(n + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(n + 1)
    dx = x[:, None] - x[None, :]
    d = np.outer(c, 1.0 / c) / (dx + np.eye(n + 1))
    return d - np.diag(d.sum(axis=1))


def initial_condition(x: np.ndarray) -> np.ndarray:
    """u(0, x) = x^2 cos(pi x)."""
    return x**2 * np.cos(np.pi * x)


def cheb_coefficients(values: np.ndarray) -> np.ndarray:
    """Series coefficients a_k with u(x) = sum_k a_k T_k(x), from node values.

    ``values`` has shape (..., n + 1), ordered like ``cheb_nodes``.
    """
    n = values.shape[-1] - 1
    k = np.arange(n + 1)
    w = np.ones(n + 1)
    w[0] = w[-1] = 0.5
    cos = np.cos(np.pi * np.outer(np.arange(n + 1), k) / n)
    a = (2.0 / n) * (values * w) @ cos
    a[..., 0] *= 0.5
    a[..., -1] *= 0.5
    return a


def solve_chebyshev(
    n: int = N_CHEB,
    n_time: int = N_TIME,
    eps: float = EPS,
    tmax: float = TMAX,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chebyshev collocation + Radau.

    Returns ``t`` (n_time,), node values (n_time, n + 1) and u_t (n_time, n + 1).
    """
    from scipy.integrate import solve_ivp

    x = cheb_nodes(n)
    d = cheb_diff(n)
    d2 = d @ d
    d2_in = d2[1:-1, 1:-1]
    d2_bc = d2[1:-1, [0, -1]] @ np.array([-1.0, -1.0])
    e2 = eps**2

    def rhs(_, u):
        return e2 * (d2_in @ u + d2_bc) + 5.0 * u - 5.0 * u**3

    def jac(_, u):
        return e2 * d2_in + np.diag(5.0 - 15.0 * u**2)

    t = np.linspace(0.0, tmax, n_time)
    sol = solve_ivp(
        rhs,
        (0.0, tmax),
        initial_condition(x[1:-1]),
        method="Radau",
        jac=jac,
        t_eval=t,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Chebyshev solve failed: {sol.message}")
    inner = sol.y.T
    values = np.full((n_time, n + 1), -1.0)
    values[:, 1:-1] = inner
    u_t = np.zeros_like(values)
    u_t[:, 1:-1] = np.array([rhs(0.0, row) for row in inner])
    return t, values, u_t


def solve_fd(
    n: int = 8000,
    t_eval: np.ndarray | None = None,
    eps: float = EPS,
    tmax: float = TMAX,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4th-order finite differences on n + 1 uniform points + BDF.

    Returns ``t``, ``x`` (n + 1,) and u (len(t), n + 1).
    """
    from scipy.integrate import solve_ivp
    from scipy.sparse import diags as _diags

    # scipy leaves ``offsets`` unannotated with default 0, so type checkers read an int.
    diags: Any = _diags

    x = np.linspace(-1.0, 1.0, n + 1)
    h = x[1] - x[0]
    e2 = eps**2
    # Second derivative on the full grid: 5-point stencil (4th order), with the
    # 3-point stencil in the two rows next to the walls, where u is nearly flat.
    # Rows are the n - 1 interior nodes; columns are all n + 1 nodes.
    full = diags(
        [-1.0, 16.0, -30.0, 16.0, -1.0], [-1, 0, 1, 2, 3], shape=(n - 1, n + 1), format="lil"
    ) / (12.0 * h**2)
    for row in (0, n - 2):
        full[row, :] = 0.0
        full[row, row : row + 3] = np.array([1.0, -2.0, 1.0]) / h**2
    full = full.tocsc()
    lap = full[:, 1:-1]
    bc = full[:, [0, n]] @ np.array([-1.0, -1.0])

    def rhs(_, u):
        return e2 * (lap @ u + bc) + 5.0 * u - 5.0 * u**3

    def jac(_, u):
        return e2 * lap + diags([5.0 - 15.0 * u**2], [0], format="csc")

    t = np.linspace(0.0, tmax, 11) if t_eval is None else np.asarray(t_eval)
    sol = solve_ivp(
        rhs,
        (0.0, tmax),
        initial_condition(x[1:-1]),
        method="BDF",
        jac=jac,
        t_eval=t,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"finite-difference solve failed: {sol.message}")
    values = np.full((len(t), n + 1), -1.0)
    values[:, 1:-1] = sol.y.T
    return t, x, values


def generate(path: Path = DATA_FILE, eps: float = EPS, tmax: float = TMAX) -> None:
    """Solve once and write the reference file."""
    t, values, u_t = solve_chebyshev(N_CHEB, N_TIME, eps, tmax)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written under another name first: jobs that start together never read half a file.
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.npz")
    np.savez_compressed(
        tmp,
        eps=eps,
        tmax=tmax,
        t=t,
        coef=cheb_coefficients(values),
        coef_t=cheb_coefficients(u_t),
    )
    tmp.replace(path)


def _clenshaw(a: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Sum_k a_k T_k(x) for a of shape (n + 1,) and scalar x."""

    def step(carry, ak):
        b1, b2 = carry
        return (ak + 2.0 * x * b1 - b2, b1), None

    zero = jnp.zeros_like(x)
    (b1, b2), _ = jax.lax.scan(step, (zero, zero), a[:0:-1])
    return a[0] + x * b1 - b2


class AllenCahnReference:
    """Callable reference ``u_ref(t_x)``: shape (..., 2) in, (..., 1) out."""

    def __init__(self, eps: float, tmax: float, path: Path = DATA_FILE):
        if not path.exists():
            generate(path)
        with np.load(path) as f:
            stored_eps, stored_tmax = float(f["eps"]), float(f["tmax"])
            t, coef, coef_t = f["t"], f["coef"], f["coef_t"]
        if not (
            np.isclose(eps, stored_eps, rtol=1e-12, atol=0.0)
            and np.isclose(tmax, stored_tmax, rtol=1e-12, atol=0.0)
        ):
            raise ValueError(
                f"Allen-Cahn reference was computed for eps={stored_eps}, "
                f"tmax={stored_tmax}; got eps={eps}, tmax={tmax}. "
                "Regenerate with `python -m src.problems._reference` "
                "after changing EPS/TMAX."
            )
        self.eps, self.tmax = stored_eps, stored_tmax
        self._t0, self._dt = float(t[0]), float(t[1] - t[0])
        self._n_time = len(t)
        self._coef, self._coef_t = coef, coef_t

    def __call__(self, t_x: jnp.ndarray) -> jnp.ndarray:
        t_x = jnp.asarray(t_x)
        coef = jnp.asarray(self._coef)
        coef_t = jnp.asarray(self._coef_t)
        t, x = t_x[..., 0], t_x[..., 1]
        s = (t - self._t0) / self._dt
        i = jnp.clip(jnp.floor(s), 0, self._n_time - 2).astype(int)
        r = s - i
        h00 = (1 + 2 * r) * (1 - r) ** 2
        h10 = r * (1 - r) ** 2
        h01 = r**2 * (3 - 2 * r)
        h11 = r**2 * (r - 1)
        a = (
            h00[..., None] * coef[i]
            + h01[..., None] * coef[i + 1]
            + self._dt * (h10[..., None] * coef_t[i] + h11[..., None] * coef_t[i + 1])
        )
        flat = a.reshape(-1, a.shape[-1])
        out = jax.vmap(_clenshaw)(flat, x.reshape(-1))
        return out.reshape(x.shape + (1,))


def allen_cahn_reference(eps: float, tmax: float) -> AllenCahnReference | None:
    """Stored reference solution, or None (with a warning) if eps or tmax differ."""
    try:
        return AllenCahnReference(eps, tmax)
    except ValueError as err:
        warnings.warn(f"{err} This run reports losses but no solution error.", stacklevel=2)
        return None


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    generate()
    print(f"wrote {DATA_FILE} ({DATA_FILE.stat().st_size / 1e6:.2f} MB)", file=sys.stderr)
