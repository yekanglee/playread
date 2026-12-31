"""Outcome-trained baselines for strategies outside the training population: an embedding with a
pairwise readout (fitted by `baselines.embedding.train_readout`), and Blade-Chest with part of each new
strategy's own results.

Both start from the labeled matches of the training population, labels [n_train, n_cols]: the margin of
every training strategy against each of the first n_cols training strategies.
"""

from __future__ import annotations

import torch
from torch import Tensor

from playread.baselines.embedding import PairReadout
from playread.baselines.ratings import blade_chest_fit


def label_mask(labels: Tensor) -> Tensor:
    """All cells observed except a strategy against itself."""
    mask = torch.ones_like(labels)
    for c in range(labels.shape[1]):
        mask[c, c] = 0.0
    return mask


def readout_table(readout: PairReadout, queries: Tensor, opponents: Tensor) -> Tensor:
    """Predicted margins [n_queries, n_opponents] from embeddings."""
    with torch.no_grad():
        return torch.stack([readout(q[None].expand(len(opponents), -1), opponents) for q in queries]).cpu()


def blade_chest_new_rows(
    labels: Tensor,
    mask: Tensor,
    new_margins: Tensor,
    *,
    fraction: float = 0.4,
    mask_seed: int = 1,
    rank: int = 4,
    steps: int = 8000,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Blade-Chest on the training population plus new strategies that reveal a random `fraction` of
    their margins against the first n_pool training strategies, new_margins [n_new, n_pool]. Returns
    the completed margins of the new strategies [n_new, n_pool]."""
    n_train, n_cols = labels.shape
    n_new, n_pool = new_margins.shape
    n = n_train + n_new
    Y = torch.zeros(n, n, device=device)
    M = torch.zeros(n, n, device=device)
    Y[:n_train, :n_cols] = labels.to(device)
    M[:n_train, :n_cols] = mask.to(device)
    Y[:n_cols, :n_train] = torch.where(M[:n_cols, :n_train] > 0, Y[:n_cols, :n_train], -Y[:n_train, :n_cols].T)
    M[:n_cols, :n_train] = torch.maximum(M[:n_cols, :n_train], mask.T.to(device))
    g = torch.Generator().manual_seed(mask_seed)
    seen = (torch.rand(n_new, n_pool, generator=g) < fraction).float().to(device)
    Y[n_train:, :n_pool] = new_margins.to(device)
    M[n_train:, :n_pool] = seen
    Y[:n_pool, n_train:] = -new_margins.T.to(device)
    M[:n_pool, n_train:] = seen.T
    fit = blade_chest_fit(Y, M, rank=rank, steps=steps, lr=lr, weight_decay=weight_decay)
    return fit[n_train:, :n_pool].cpu()
