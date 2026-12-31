"""Behavioral cloning: one MLP policy per strategy, fitted on its record alone."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from playread.games.hill import ACTION_DIM


class MLPPolicy:
    """A state -> action network as a deterministic, memoryless policy."""

    def __init__(self, net: nn.Module):
        self.net = net

    def reset(self, batch_size: int, device) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        return self.net(s)

    def observe(self, *args) -> None:
        pass


def fit_bc(
    states: Tensor,
    actions: Tensor,
    hidden: int = 64,
    steps: int = 300,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> MLPPolicy:
    """Fit an MLP to one strategy's record (states [R, T, F], actions [R, T, 2]) by full-batch regression."""
    torch.manual_seed(seed)
    state_dim = states.shape[-1]
    net = nn.Sequential(
        nn.Linear(state_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, ACTION_DIM)
    ).to(device)
    x, y = states.reshape(-1, state_dim).to(device), actions.reshape(-1, ACTION_DIM).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((net(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    net.requires_grad_(False)
    return MLPPolicy(net)
