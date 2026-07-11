"""Flatten / unflatten PyTorch neural-network parameters."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def flatten_params(model: torch.nn.Module) -> tuple[np.ndarray, torch.nn.Module]:
    """Return a 1-D parameter vector and the model (used as unflatten target)."""
    vec = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().numpy()
    return np.asarray(vec, dtype=np.float64), model


def unflatten_params(vec: np.ndarray, model: torch.nn.Module) -> torch.nn.Module:
    """Load a flat vector into ``model`` parameters in-place."""
    load_vector(model, vec)
    return model


def load_vector(model: torch.nn.Module, vec: np.ndarray) -> None:
    """Copy flat weights into ``model`` (respecting each parameter's dtype)."""
    theta = np.asarray(vec, dtype=np.float64)
    offset = 0
    with torch.no_grad():
        for param in model.parameters():
            n = param.numel()
            chunk = torch.as_tensor(theta[offset : offset + n], dtype=param.dtype).view_as(param)
            param.copy_(chunk)
            offset += n


def replace_nn_params(model: torch.nn.Module, nn_params: torch.nn.Module) -> torch.nn.Module:
    """Return ``nn_params`` (PINA stores weights directly on the module)."""
    return nn_params


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def tree_l2(a: torch.nn.Module, b: torch.nn.Module) -> float:
    """L2 distance between two models' parameters."""
    va, _ = flatten_params(a)
    vb, _ = flatten_params(b)
    return float(np.linalg.norm(va - vb))
