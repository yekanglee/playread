"""The pairwise readout of the outcome baseline, given the condition as an input.

The readout regresses margins from a pair of strategy embeddings and the condition's (damping, wind),
standardized over the nine conditions. It learns from labelled matches in the conditions it is given
and has no labels in the others.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from playread.games.hill import CONDITIONS

logger = logging.getLogger(__name__)


def condition_features() -> Tensor:
    """(damping, wind) of every condition, standardized over the nine [9, 2]."""
    x = torch.tensor([list(c) for c in CONDITIONS], dtype=torch.float32)
    return (x - x.mean(0)) / x.std(0)


class ConditionReadout(nn.Module):
    """f(i, j, c) - f(j, i, c), halved: antisymmetric in the pair under every condition."""

    def __init__(self, d: int, hidden: int = 128, n_features: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d + n_features, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, ei: Tensor, ej: Tensor, cond: Tensor) -> Tensor:
        a = self.net(torch.cat([ei, ej, cond], -1))
        b = self.net(torch.cat([ej, ei, cond], -1))
        return (a - b)[..., 0] * 0.5


def train_condition_readout(
    embeddings: Tensor,
    margins: dict[int, Tensor],
    mask: Tensor,
    *,
    label_share: float,
    steps: int = 5000,
    batch_size: int = 65536,
    lr: float = 1e-3,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> ConditionReadout:
    """Fit a condition readout to labelled cells of margin matrices, one per labelled condition.

    `margins[c]` [n, m] holds the margins under condition c with rows and columns indexed as in
    `train_readout`. Each condition keeps a fixed random `label_share` of the observed cells of `mask`.
    Each step draws one labelled condition, then `batch_size` of its cells with replacement.
    """
    labelled: Sequence[int] = list(margins)
    torch.manual_seed(seed)
    readout = ConditionReadout(embeddings.shape[1]).to(device)
    opt = torch.optim.Adam(readout.parameters(), lr=lr)
    E = embeddings.to(device)
    ii, jj = mask.nonzero(as_tuple=True)
    ii, jj = ii.to(device), jj.to(device)
    Y = {c: margins[c].to(device) for c in labelled}
    C = condition_features().to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    cell_generator = torch.Generator().manual_seed(1000 + seed)
    n_cells = int(label_share * len(ii))
    cells = {c: torch.randperm(len(ii), generator=cell_generator)[:n_cells].to(device) for c in labelled}
    log(f"label budget: {n_cells * len(labelled)} cells over {len(labelled)} conditions")
    for step in range(steps):
        c = labelled[int(torch.randint(len(labelled), (1,), generator=generator, device=device))]
        b = cells[c][
            torch.randint(len(cells[c]), (min(batch_size, len(cells[c])),), device=device, generator=generator)
        ]
        cond = C[c][None].expand(len(b), -1)
        loss = ((readout(E[ii[b]], E[jj[b]], cond) - Y[c][ii[b], jj[b]]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            log(f"readout step {step}: mse {float(loss):.4f} (condition c{c})")
    readout.requires_grad_(False)
    return readout


def predict(readout: ConditionReadout, e_test: Tensor, e_pool: Tensor, condition_index: int) -> Tensor:
    """Margins of each test embedding against each pool embedding under one condition [n_test, n_pool]."""
    cond = condition_features().to(e_pool.device)[condition_index][None].expand(len(e_pool), -1)
    with torch.no_grad():
        return torch.stack([readout(e[None].expand(len(e_pool), -1), e_pool, cond) for e in e_test]).cpu()
