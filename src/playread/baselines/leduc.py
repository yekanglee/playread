"""Table reads of a Leduc record: counts, counts shrunk toward the population mean, and the population basis.

The population basis is a low-rank model of action logits, Phi(x_s) z with a K-dimensional code z per
strategy, fitted as an auto-decoder on the training tables. A record is read by fitting z to the recorded
actions under the Gaussian prior of the training codes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from playread.data.leduc import Record, counts_from_records
from playread.games.leduc import LeducTree, normalise

LAMBDA_GRID = (0.1, 1.0, 10.0)
ALPHA_GRID = (0.5, 2.0, 8.0, 32.0)


class Basis(nn.Module):
    def __init__(self, tree: LeducTree, K: int = 16, hidden: int = 128):
        super().__init__()
        self.K, self.A, self.S = K, tree.A, tree.S
        self.net = nn.Sequential(
            nn.Linear(tree.X.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, tree.A * K),
        )  # fmt: skip

    def logits(self, X: torch.Tensor, M: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Action logits [n, S, A] of codes z [n, K], illegal actions masked."""
        phi = self.net(X).view(self.S, self.A, self.K)
        return torch.einsum("sak,nk->nsa", phi, z).masked_fill(~M[None], -1e9)


def fit_basis(
    tree: LeducTree,
    tables: np.ndarray,
    rows: Sequence[int],
    K: int = 16,
    epochs: int = 3000,
    lr: float = 3e-3,
    device="cpu",
    seed: int = 0,
    weights: np.ndarray | None = None,
    log: Callable[[str], None] = print,
) -> tuple[Basis, torch.Tensor, torch.Tensor]:
    """Fit the basis and one code per row. Returns the frozen basis and the mean and precision of the codes.

    With `weights` (one per row, summing to one) the loss is the weighted mean of the per-row
    cross-entropies and the code prior uses the weighted mean and covariance; that variant runs on the CPU.
    """
    torch.manual_seed(seed)
    if weights is not None:
        device = "cpu"
    X, M = torch.as_tensor(tree.X, device=device), torch.as_tensor(tree.mask, device=device)
    Y = torch.as_tensor(tables[rows], dtype=torch.float32, device=device)
    basis = Basis(tree, K).to(device)
    Z = nn.Parameter(0.1 * torch.randn(len(rows), K, device=device))
    om = None if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    opt = torch.optim.Adam([*basis.parameters(), Z], lr=lr)
    for it in range(epochs):
        opt.zero_grad()
        lp = torch.log_softmax(basis.logits(X, M, Z), -1)
        if om is None:
            ce = None
            loss = -(Y * lp.masked_fill(~M[None], 0.0)).sum(-1).mean() + 1e-4 * (Z**2).sum(-1).mean()
        else:
            ce = -(Y * lp.masked_fill(~M[None], 0.0)).sum(-1).mean(-1)
            loss = (om * ce).sum() + 1e-4 * (om * (Z**2).sum(-1)).sum()
        loss.backward()
        opt.step()
        if it % 1000 == 0 or it == epochs - 1:
            msg = f"cross-entropy {float(loss):.4f}" if ce is None else (
                f"weighted cross-entropy {float((om * ce).sum()):.4f}, unweighted {float(ce.mean()):.4f}"
            )  # fmt: skip
            log(f"  basis it {it}: {msg}")
    for p in basis.parameters():
        p.requires_grad_(False)
    if om is None:
        Zt = Z.detach()
        mu, cov = Zt.mean(0), torch.cov(Zt.T) + 1e-3 * torch.eye(K, device=device)
        return basis, mu, torch.linalg.inv(cov)
    Zt, omd = Z.detach().double(), om.double()
    mu = (omd[:, None] * Zt).sum(0)
    cov = torch.cov(Zt.T, aweights=omd) + 1e-3 * torch.eye(K, dtype=torch.float64)
    return basis, mu.float(), torch.linalg.inv(cov).float()


def read_basis(
    tree: LeducTree,
    basis: Basis,
    mu: torch.Tensor,
    prec: torch.Tensor,
    record: Record,
    rows: Sequence[int],
    k: int,
    lam: float,
    device="cpu",
) -> np.ndarray:
    """MAP code of each record under the prior N(mu, (lam prec)^-1), by L-BFGS: tables [len(rows), S, A]."""
    X, M = torch.as_tensor(tree.X, device=device), torch.as_tensor(tree.mask, device=device)
    out = np.zeros((len(rows), tree.S, tree.A))
    for r, i in enumerate(rows):
        m = record["mask"][i, :k]
        idx = torch.as_tensor(record["info"][i, :k][m], device=device)
        act = torch.as_tensor(record["action"][i, :k][m], device=device)
        z = mu.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([z], lr=0.5, max_iter=40, line_search_fn="strong_wolfe")

        def closure(z=z, opt=opt, idx=idx, act=act):
            opt.zero_grad()
            lp = torch.log_softmax(basis.logits(X, M, z[None])[0], -1)
            d = z - mu
            loss = -lp[idx, act].sum() + 0.5 * lam * d @ prec @ d
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            out[r] = torch.softmax(basis.logits(X, M, z.detach()[None])[0], -1).double().cpu().numpy()
    return normalise(out, tree.mask)


def read_counts(
    tree: LeducTree,
    record: Record,
    rows: Sequence[int],
    k: int,
    prior: float = 1.0,
    popmean: np.ndarray | None = None,
    alpha: float = 0.0,
) -> np.ndarray:
    """Counts with a Laplace prior, or with popmean None replaced by alpha pseudo-counts of the population mean."""
    c = counts_from_records(tree, record, rows, k)
    base = prior * tree.mask[None].astype(float) if popmean is None else alpha * popmean[None]
    return normalise(c + base, tree.mask)


def heldout_ll(tables: np.ndarray, tree: LeducTree, record: Record, rows: Sequence[int], k_from: int, k_to: int):
    """Mean log-likelihood of the hands k_from..k_to-1 of each record under the read tables."""
    v = []
    for r, i in enumerate(rows):
        m = record["mask"][i, k_from:k_to]
        s, a = record["info"][i, k_from:k_to][m], record["action"][i, k_from:k_to][m]
        if len(s):
            v.append(np.log(np.clip(tables[r][s, a], 1e-9, 1)).mean())
    return float(np.mean(v))


@dataclass
class PopulationBaselines:
    """The shrinkage prior and the fitted basis, with the prior strengths chosen per record regime."""

    tree: LeducTree
    basis: Basis
    mu: torch.Tensor
    prec: torch.Tensor
    popmean: np.ndarray
    lam: dict[str, float] = field(default_factory=dict)
    alpha: dict[str, float] = field(default_factory=dict)
    device: str = "cpu"

    def tune(
        self, records: dict[str, Record], rows: Sequence[int], kmax: int, k: int = 4, extra: int = 32
    ) -> dict[str, tuple[dict, dict]]:
        """Choose lam and alpha per regime by the likelihood of the extra hands of validation records read
        from their first k hands. Returns the likelihood of every grid value."""
        scores = {}
        for m, rec in records.items():
            ls = {lam: heldout_ll(read_basis(self.tree, self.basis, self.mu, self.prec, rec, rows, k, lam, self.device),
                                  self.tree, rec, rows, kmax, kmax + extra) for lam in LAMBDA_GRID}  # fmt: skip
            als = {a: heldout_ll(read_counts(self.tree, rec, rows, k, popmean=self.popmean, alpha=a),
                                 self.tree, rec, rows, kmax, kmax + extra) for a in ALPHA_GRID}  # fmt: skip
            self.lam[m], self.alpha[m] = max(ls, key=ls.get), max(als, key=als.get)
            scores[m] = (ls, als)
        return scores

    def read(self, method: str, record: Record, rows: Sequence[int], k: int, regime: str) -> np.ndarray:
        if method == "tabular":
            return read_counts(self.tree, record, rows, k)
        if method == "shrinkage":
            return read_counts(self.tree, record, rows, k, popmean=self.popmean, alpha=self.alpha[regime])
        if method == "basis":
            return read_basis(self.tree, self.basis, self.mu, self.prec, record, rows, k, self.lam[regime], self.device)
        raise ValueError(method)

    def state_dict(self) -> dict:
        return dict(state={k: v.clone() for k, v in self.basis.state_dict().items()}, mu=self.mu, prec=self.prec,
                    popmean=self.popmean, lam=dict(self.lam), alpha=dict(self.alpha))  # fmt: skip

    @classmethod
    def from_state_dict(cls, tree: LeducTree, d: dict, K: int = 16) -> PopulationBaselines:
        basis = Basis(tree, K)
        basis.load_state_dict(d["state"])
        for p in basis.parameters():
            p.requires_grad_(False)
        return cls(tree, basis, d["mu"], d["prec"], d["popmean"], dict(d.get("lam", {})), dict(d.get("alpha", {})))
