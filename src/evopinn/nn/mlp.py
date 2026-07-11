"""PINN MLP construction via PINA FeedForward."""

from __future__ import annotations

import torch
from pina.model import FeedForward


def create_feedforward(
    *,
    input_dimensions: int = 2,
    width: int = 32,
    depth: int = 3,
    output_dimensions: int = 1,
) -> FeedForward:
    """Create a PINA ``FeedForward`` MLP with ``depth`` hidden layers of width ``width``."""
    layers = [int(width)] * int(depth)
    return FeedForward(
        input_dimensions=int(input_dimensions),
        output_dimensions=int(output_dimensions),
        layers=layers,
    )


def create_pinn_mlp(
    seed: int,
    *,
    in_size: int = 2,
    width: int = 32,
    depth: int = 3,
    out_size: int = 1,
    **_,
) -> tuple[FeedForward, FeedForward]:
    """Create a PINA MLP with a deterministic seed (compat with random-ref sampling)."""
    torch.manual_seed(int(seed))
    model = create_feedforward(
        input_dimensions=int(in_size),
        width=int(width),
        depth=int(depth),
        output_dimensions=int(out_size),
    )
    return model, model
