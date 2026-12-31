"""Embedding plus readout: a strategy is a vector and payoffs are regressed from pairs of vectors.

TrajectoryEncoder  a transformer over each recorded episode, mean-pooled over steps and episodes, trained
                   contrastively: two disjoint halves of a strategy's record must embed close (NT-Xent).
PairReadout        an antisymmetric MLP on [e_i, e_j] -> margin, fitted on observed population margins.

The readout needs payoff labels and predicts payoffs directly, without play.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from playread.data.hill import Record
from playread.games.hill import ACTION_DIM, STATE_FEATURES

logger = logging.getLogger(__name__)


class TrajectoryEncoder(nn.Module):
    def __init__(
        self, d: int = 64, layers: int = 2, heads: int = 4, max_len: int = 100, out: int = 32,
        state_dim: int = len(STATE_FEATURES),
    ):  # fmt: skip
        super().__init__()
        self.tok = nn.Linear(state_dim + 2 * ACTION_DIM, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.proj = nn.Linear(d, out)

    def episode(self, states: Tensor, own: Tensor, opp: Tensor) -> Tensor:
        """states [B, T, F], actions [B, T, 2] -> one vector per episode [B, out]."""
        x = self.tok(torch.cat([states, own, opp], -1)) + self.pos[:, : states.shape[1]]
        return self.proj(self.enc(x).mean(1))

    def record(self, states: Tensor, own: Tensor, opp: Tensor) -> Tensor:
        """states [n, R, T, F] -> one vector per strategy [n, out], the mean of its episode vectors."""
        n, R, T, F = states.shape
        e = self.episode(states.reshape(n * R, T, F), own.reshape(n * R, T, -1), opp.reshape(n * R, T, -1))
        return e.view(n, R, -1).mean(1)


def nt_xent(z1: Tensor, z2: Tensor, tau: float = 0.1) -> Tensor:
    z1, z2 = nn.functional.normalize(z1, dim=1), nn.functional.normalize(z2, dim=1)
    logits = z1 @ z2.T / tau
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits.T, labels))


def train_encoder(
    records: Record,
    rows: Sequence[int],
    *,
    epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> TrajectoryEncoder:
    torch.manual_seed(seed)
    enc = TrajectoryEncoder(state_dim=records["state"].shape[-1]).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    S, A, O = records["state"], records["action"], records["opp_action"]
    R = S.shape[1]
    rows = torch.tensor(rows)
    g = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        perm = rows[torch.randperm(len(rows), generator=g)]
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            order = torch.randperm(R, generator=g)
            h1, h2 = order[: R // 2], order[R // 2 :]
            e1 = enc.record(S[sel][:, h1].to(device), A[sel][:, h1].to(device), O[sel][:, h1].to(device))
            e2 = enc.record(S[sel][:, h2].to(device), A[sel][:, h2].to(device), O[sel][:, h2].to(device))
            loss = nt_xent(e1, e2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            n_batches += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            log(f"encoder epoch {epoch}: nt-xent {total / n_batches:.3f}")
    enc.requires_grad_(False)
    return enc


def encode_all(enc: TrajectoryEncoder, records: Record, device: torch.device | str = "cpu", chunk: int = 32) -> Tensor:
    S, A, O = records["state"], records["action"], records["opp_action"]
    with torch.no_grad():
        return torch.cat(
            [enc.record(S[c0 : c0 + chunk].to(device), A[c0 : c0 + chunk].to(device), O[c0 : c0 + chunk].to(device))
             for c0 in range(0, S.shape[0], chunk)]
        )  # fmt: skip


class PairReadout(nn.Module):
    """f(i, j) - f(j, i), halved, so a strategy against itself scores 0."""

    def __init__(self, d: int = 32, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, ei: Tensor, ej: Tensor) -> Tensor:
        return (self.net(torch.cat([ei, ej], -1)) - self.net(torch.cat([ej, ei], -1)))[..., 0] * 0.5


def train_readout(
    embeddings: Tensor,
    margins: Tensor,
    mask: Tensor,
    *,
    steps: int = 5000,
    batch_size: int | None = 65536,
    lr: float = 1e-3,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> PairReadout:
    """Fit a readout to the observed cells of a margin matrix.

    Row i of `margins` [n, m] is the strategy of embedding row i and column j the strategy of embedding
    row j, so m <= n. Each step uses `batch_size` observed cells drawn with replacement, or all of them
    when `batch_size` is None.
    """
    torch.manual_seed(seed)
    readout = PairReadout(embeddings.shape[1]).to(device)
    opt = torch.optim.Adam(readout.parameters(), lr=lr)
    E, Y = embeddings.to(device), margins.to(device)
    ii, jj = mask.nonzero(as_tuple=True)
    ii, jj = ii.to(device), jj.to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    for step in range(steps):
        i, j = ii, jj
        if batch_size is not None:
            b = torch.randint(len(ii), (min(batch_size, len(ii)),), device=device, generator=generator)
            i, j = ii[b], jj[b]
        loss = ((readout(E[i], E[j]) - Y[i, j]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            log(f"readout step {step}: mse {float(loss):.4f}")
    readout.requires_grad_(False)
    return readout
