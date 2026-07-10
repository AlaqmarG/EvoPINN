"""Solution field visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_solution_field(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    domain: dict[str, float],
    path: str | Path,
    *,
    n_t: int = 50,
    n_x: int = 100,
    title: str = "u(t, x)",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    t = np.linspace(domain["tmin"], domain["tmax"], n_t)
    x = np.linspace(domain["xmin"], domain["xmax"], n_x)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    pts = np.stack([tt.ravel(), xx.ravel()], axis=-1)

    vals = []
    for z in pts:
        vals.append(float(np.asarray(predict_fn(jnp.asarray(z))).reshape(())))
    U = np.asarray(vals).reshape(n_t, n_x)

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(
        U.T,
        extent=[domain["tmin"], domain["tmax"], domain["xmin"], domain["xmax"]],
        origin="lower",
        aspect="auto",
        cmap="viridis",
    )
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
