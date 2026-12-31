"""How differently strategies act on one common set of states.

A strategy's fingerprint is its mean action on every state of the set (concatenated), and two strategies
are compared by the mean absolute difference of their fingerprints.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from playread.rl.ppo import AgentBank
from playread.strategies.hill import ScriptedPolicy

# Internal states of an adaptive scripted strategy: (opponent aggression estimate, rammed).
SCRIPTED_MODES = ((0.0, 0.0), (0.8, 0.0), (0.8, 1.0))


def scripted_fingerprints(params: Sequence[dict], states: Tensor, modes=SCRIPTED_MODES, chunk: int = 200) -> Tensor:
    """Noise-free actions of scripted strategies on states [S, F] in each internal mode -> [n, modes * S * 2]."""
    n_states, device = states.shape[0], states.device
    out = []
    for c0 in range(0, len(params), chunk):
        sel = params[c0 : c0 + chunk]
        policy = ScriptedPolicy([p for p in sel for _ in range(n_states)], device)
        policy.p["noise"] = torch.zeros_like(policy.p["noise"])
        B = len(sel) * n_states
        s = states.repeat(len(sel), 1)
        acts = []
        for aggression, rammed in modes:
            policy.reset(B, device)
            policy.aggression = torch.full((B,), aggression, device=device)
            policy.rammed = torch.full((B,), rammed, device=device)
            with torch.no_grad():
                acts.append(policy(s, 0).view(len(sel), n_states * 2))
        out.append(torch.cat(acts, 1))
    return torch.cat(out)


def agent_fingerprints(bank: AgentBank, states: Tensor, opp_actions: Tensor) -> tuple[Tensor, Tensor]:
    """Mean actions of every agent on states [S, F], with the opponent's last action at zero and at
    opp_actions [S, 2] -> two tensors [n_agents, S * 2]."""
    n, n_states = bank.n_agents, states.shape[0]
    ids = torch.arange(n, device=states.device).repeat_interleave(n_states)
    s, o = states.repeat(n, 1), opp_actions.repeat(n, 1)
    out = []
    for prev in (torch.zeros_like(o), o):
        with torch.no_grad():
            mu, _ = bank.actor(torch.cat([s, prev], -1)[:, None], ids)
        out.append(mu[:, 0].view(n, n_states * 2))
    return out[0], out[1]


def pairwise_distances(X: Tensor, chunk: int = 64) -> Tensor:
    """Mean absolute difference between every pair of rows [n, n]."""
    D = torch.empty(len(X), len(X), device=X.device)
    for i in range(0, len(X), chunk):
        D[i : i + chunk] = (X[i : i + chunk, None] - X[None]).abs().mean(-1)
    return D


def effective_dims(X: Tensor, levels=(0.5, 0.9, 0.95, 0.99)) -> dict[str, int]:
    """Principal components needed to explain each level of the variance of the rows."""
    sv = torch.linalg.svdvals((X - X.mean(0)).float()) ** 2
    cum = np.cumsum((sv / sv.sum()).cpu().numpy())
    return {f"n{int(p * 100)}": int(np.searchsorted(cum, p) + 1) for p in levels}


def distance_summary(X: Tensor) -> tuple[dict, Tensor]:
    """Scale, quantiles of the pairwise distance, nearest-neighbour distances and effective dimensions of
    fingerprints X, and the distance matrix."""
    D = pairwise_distances(X)
    off = D[~torch.eye(len(X), dtype=torch.bool, device=X.device)]
    D2 = D.clone()
    D2.fill_diagonal_(float("inf"))
    nn = D2.min(1).values
    r = dict(
        n=len(X), scale=float(X.abs().mean()), p05=float(off.quantile(0.05)), median=float(off.median()),
        p95=float(off.quantile(0.95)), nn_median=float(nn.median()), nn_min=float(nn.min()), dims=effective_dims(X),
    )  # fmt: skip
    r["median_over_scale"] = r["median"] / r["scale"]
    return r, D


def group_distances(D: Tensor, labels: Sequence) -> dict:
    """Per label: count, median distance within the group and median distance to everyone else."""
    labels = np.asarray(labels)
    out = {}
    for value in sorted(set(labels.tolist())):
        m = torch.as_tensor(labels == value, device=D.device)
        within = D[m][:, m]
        within = within[~torch.eye(int(m.sum()), dtype=torch.bool, device=D.device)]
        out[value] = dict(
            n=int(m.sum()), within=float(within.median()) if len(within) else None, other=float(D[m][:, ~m].median())
        )
    return out
