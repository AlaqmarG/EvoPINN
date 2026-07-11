"""Loss / fitness curve plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evopinn.viz.loss_history import LOSS_HISTORY_KEYS, LOSS_PLOT_LABELS


def plot_loss_curves(history: dict[str, list], path: str | Path, title: str = "Training") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    plotted = False
    for key in LOSS_HISTORY_KEYS:
        vals = history.get(key)
        if not vals:
            continue
        y = np.asarray(vals, dtype=float)
        y = np.clip(y, 1e-16, None)
        steps = np.arange(1, len(y) + 1)
        ax.semilogy(steps, y, label=LOSS_PLOT_LABELS[key])
        plotted = True
    if not plotted:
        for name, vals in history.items():
            if not vals or name in {"n_gen", "best_fitness", "mean_fitness", "mean_sum_objectives"}:
                continue
            y = np.clip(np.asarray(vals, dtype=float), 1e-16, None)
            ax.semilogy(np.arange(1, len(y) + 1), y, label=name)
            plotted = True
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    if plotted:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
