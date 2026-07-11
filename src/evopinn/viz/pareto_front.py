"""Pareto / objective-space figures (2D pairs + 3D in one layout)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from evopinn.metrics.pareto import nondominated_front
from evopinn.viz.objective_space import OBJECTIVE_AXIS_LABELS

_PAIR_SPECS = (
    (0, 1, 0),
    (0, 2, 1),
    (1, 2, 2),
)

_LOG_FLOOR = 1e-16


def _prepare_F(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return F.reshape(0, 3)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if F.shape[1] < 3:
        pad = np.full((F.shape[0], 3 - F.shape[1]), np.nan)
        F = np.hstack([F, pad])
    F = F[:, :3]
    return np.clip(F, _LOG_FLOOR, None)


def _create_objective_figure(title: str, *, with_colorbar: bool = False):
    if with_colorbar:
        fig = plt.figure(figsize=(11.5, 8))
        gs = fig.add_gridspec(
            2,
            3,
            width_ratios=[1.0, 1.0, 0.045],
            wspace=0.38,
            hspace=0.42,
            left=0.07,
            right=0.90,
            top=0.90,
            bottom=0.10,
        )
        axes_2d = [
            fig.add_subplot(gs[0, 0]),
            fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]),
        ]
        ax_3d = fig.add_subplot(gs[1, 1], projection="3d")
        cax = fig.add_subplot(gs[:, 2])
    else:
        fig = plt.figure(figsize=(10, 8))
        gs = fig.add_gridspec(
            2,
            2,
            wspace=0.35,
            hspace=0.40,
            left=0.08,
            right=0.96,
            top=0.90,
            bottom=0.12,
        )
        axes_2d = [
            fig.add_subplot(gs[0, 0]),
            fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]),
        ]
        ax_3d = fig.add_subplot(gs[1, 1], projection="3d")
        cax = None
    fig.suptitle(title, fontsize=11)
    return fig, axes_2d, ax_3d, cax


def _apply_log_axes(axes_2d, ax_3d) -> None:
    for ax in axes_2d:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax_3d.set_xscale("log")
    ax_3d.set_yscale("log")
    ax_3d.set_zscale("log")


def _style_3d_grid(ax_3d, *, alpha: float = 0.22) -> None:
    """Reduce 3D pane/grid opacity so scatter points remain readable."""
    ax_3d.grid(True, alpha=alpha)
    pane_alpha = alpha * 0.35
    grid_color = (0.55, 0.55, 0.55, alpha)
    for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
        axis.pane.set_alpha(pane_alpha)
        axis._axinfo["grid"]["color"] = grid_color
        axis._axinfo["grid"]["linewidth"] = 0.5


def _label_axes(axes_2d, ax_3d) -> None:
    for i, j, ax_idx in _PAIR_SPECS:
        ax = axes_2d[ax_idx]
        ax.set_xlabel(OBJECTIVE_AXIS_LABELS[i])
        ax.set_ylabel(OBJECTIVE_AXIS_LABELS[j])
    ax_3d.set_xlabel(OBJECTIVE_AXIS_LABELS[0])
    ax_3d.set_ylabel(OBJECTIVE_AXIS_LABELS[1])
    ax_3d.set_zlabel(OBJECTIVE_AXIS_LABELS[2])


def _scatter_front(
    F: np.ndarray,
    axes_2d,
    ax_3d,
    *,
    color: str | tuple | None = None,
    alpha: float = 0.85,
    size: float = 24,
    label: str | None = None,
    highlight_idx: int | None = None,
    highlight_label: str = "selected",
) -> None:
    F = _prepare_F(F)
    if F.size == 0:
        return
    nd = nondominated_front(F) if F.shape[0] > 1 else F
    scatter_kw = {"s": size, "alpha": alpha}
    if color is not None:
        scatter_kw["color"] = color
    if label is not None:
        scatter_kw["label"] = label

    for i, j, ax_idx in _PAIR_SPECS:
        axes_2d[ax_idx].scatter(nd[:, i], nd[:, j], **scatter_kw)
    ax_3d.scatter(nd[:, 0], nd[:, 1], nd[:, 2], **scatter_kw)

    if highlight_idx is not None and 0 <= highlight_idx < len(F):
        hi = _prepare_F(F[highlight_idx : highlight_idx + 1])[0]
        hi_kw = {"s": 90, "marker": "*", "color": "crimson", "zorder": 5}
        for i, j, ax_idx in _PAIR_SPECS:
            axes_2d[ax_idx].scatter(hi[i], hi[j], label=highlight_label, **hi_kw)
        ax_3d.scatter(hi[0], hi[1], hi[2], **hi_kw)


def plot_pareto_front(
    F: np.ndarray,
    path: str | Path,
    *,
    highlight_idx: int | None = None,
    title: str = "Pareto front",
) -> Path:
    """Final front: three 2D objective pairs plus one 3D view."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes_2d, ax_3d, _cax = _create_objective_figure(title, with_colorbar=False)
    _scatter_front(
        F,
        axes_2d,
        ax_3d,
        color="C0",
        label="Pareto front",
        highlight_idx=highlight_idx,
    )
    _label_axes(axes_2d, ax_3d)
    _apply_log_axes(axes_2d, ax_3d)
    _style_3d_grid(ax_3d)
    handles, labels = axes_2d[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_objective_trajectory(
    trajectory: list[np.ndarray],
    path: str | Path,
    *,
    step_indices: list[int] | None = None,
    highlight_idx: int | None = None,
    final_front: np.ndarray | None = None,
    title: str = "Objective trajectory",
) -> Path:
    """Overlay per-step fronts with a step-index color gradient."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not trajectory:
        return path

    fig, axes_2d, ax_3d, cax = _create_objective_figure(title, with_colorbar=True)
    if step_indices is None:
        step_indices = list(range(len(trajectory)))
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=min(step_indices), vmax=max(step_indices))

    for t, F in enumerate(trajectory):
        color = cmap(norm(step_indices[t]))
        _scatter_front(F, axes_2d, ax_3d, color=color, alpha=0.55, size=14)

    if final_front is not None and final_front.size:
        _scatter_front(
            final_front,
            axes_2d,
            ax_3d,
            color="black",
            alpha=0.95,
            size=28,
            label="final front",
            highlight_idx=highlight_idx,
        )

    _label_axes(axes_2d, ax_3d)
    _apply_log_axes(axes_2d, ax_3d)
    _style_3d_grid(ax_3d)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    if cax is not None:
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Step")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
