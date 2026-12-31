"""Ratings fitted to observed outcomes, the baselines that need the new strategy's own results.

    Elo / Bradley-Terry   y_ij ~ r_i - r_j
    Blade-Chest (inner)   y_ij ~ r_i - r_j + u_i . v_j - u_j . v_i

Both are fitted by least squares on the observed cells of a margin matrix and predict the rest.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _fit(
    y: Tensor, mask: Tensor, rank: int, steps: int = 2000, lr: float = 0.05, weight_decay: float = 1e-4, seed: int = 0
):
    n, dev = y.shape[0], y.device
    g = torch.Generator().manual_seed(seed)
    mask = mask.to(dev)
    r = torch.zeros(n, device=dev, requires_grad=True)
    u = (torch.randn(n, rank, generator=g) * 0.1).to(dev).requires_grad_(True) if rank > 0 else None
    v = (torch.randn(n, rank, generator=g) * 0.1).to(dev).requires_grad_(True) if rank > 0 else None
    params = [r] + ([u, v] if rank > 0 else [])
    opt = torch.optim.Adam(params, lr=lr)

    def predict() -> Tensor:
        p = r[:, None] - r[None, :]
        return p + u @ v.T - v @ u.T if rank > 0 else p

    for _ in range(steps):
        opt.zero_grad()
        # mean penalties, so their weight does not grow with the population
        loss = (((predict() - y) ** 2) * mask).sum() / mask.sum() + weight_decay * sum((p**2).mean() for p in params)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return predict().detach()


def elo_fit(y: Tensor, mask: Tensor, **kw) -> Tensor:
    """Predicted margins [n, n] from the observed cells of y."""
    return _fit(y, mask, rank=0, **kw)


def blade_chest_fit(y: Tensor, mask: Tensor, rank: int = 4, **kw) -> Tensor:
    """Predicted margins [n, n] from the observed cells of y."""
    return _fit(y, mask, rank=rank, **kw)


def observed_mask(n: int, fraction: float, seed: int = 0, symmetric: bool = True) -> Tensor:
    """A random set of observed cells, without the diagonal."""
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(n, n, generator=g) < fraction).float()
    m.fill_diagonal_(0.0)
    return torch.maximum(m, m.T) if symmetric else m
