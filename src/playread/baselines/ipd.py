"""Baselines for the iterated prisoner's dilemma.

count table     cooperation frequencies per (last joint move, opponent defections capped at two) cell, the
                prior 0.5 in a cell the record never visited. No training. Played exactly against another
                table (games.ipd.play_tables) or through the simulator (CountTablePlayer).
IPDANP          attentive neural process (Kim et al. 2019, deterministic path). Context points are single
                recorded rounds, the state of that round and the move made in it; the query is the state
                of the live round, so the policy is Markov in the match and reads the record only through
                cross-attention. It plays in the simulator like PlayRead.
IPDEncoder      a transformer over a match, mean-pooled, a record embedded as the mean of its matches, with
  + ScoreReadout  an MLP on a pair of embeddings fitted on observed scores. It predicts a score and never
                plays. The outcome is one side's score, not a margin, so the readout is not antisymmetric.

The state of a round is what a memory-two strategy and the count table together see: whether it is the
first round, both defection rates so far, the opponent's defections capped at two, the position in the
match and the two previous joint moves.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.baselines.embedding import nt_xent
from playread.baselines.neural_process import SetBlock
from playread.data.ipd import IPDData
from playread.games.ipd import DEFECTION_LEVELS, TURNS

logger = logging.getLogger(__name__)

# Count table -------------------------------------------------------------------------------------


def cell_counts(me: np.ndarray, op: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matches me, op [..., T] (defect indicators) -> cooperations [..., 4, 3] and visits [..., 4, 3] per
    cell, and whether the first move cooperated [...]."""
    K = DEFECTION_LEVELS
    A, B = np.asarray(me).astype(np.int64), np.asarray(op).astype(np.int64)
    lead, T = A.shape[:-1], A.shape[-1]
    A, B = A.reshape(-1, T), B.reshape(-1, T)
    n = A.shape[0]
    u = np.minimum(K - 1, np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(B, -1)[:, :-1]], -1))
    cell = (2 * A[:, :-1] + B[:, :-1]) * K + u[:, 1:]
    key = (np.arange(n)[:, None] * 4 * K + cell).ravel()
    coop = np.bincount(key, weights=(A[:, 1:] == 0).ravel().astype(float), minlength=n * 4 * K)
    visits = np.bincount(key, minlength=n * 4 * K).astype(float)
    opened = (A[:, 0] == 0).astype(float)
    return coop.reshape(*lead, 4, K), visits.reshape(*lead, 4, K), opened.reshape(lead)


def count_table(coop: np.ndarray, visits: np.ndarray, prior: float = 0.5) -> np.ndarray:
    """Cooperation probability per cell; unvisited cells take the prior."""
    return np.where(visits > 0, coop / np.maximum(visits, 1), prior)


def read_count_table(me: np.ndarray, op: np.ndarray) -> tuple[np.ndarray, float]:
    """Record me, op [k, T] -> count table [4, 3] and opening P(cooperate)."""
    coop, visits, opened = cell_counts(me, op)
    return count_table(coop.sum(0), visits.sum(0)), float(opened.mean())


class CountTablePlayer:
    """n count tables x n_opp matches each (rows strategy-major) as one batched player."""

    def __init__(self, tables: np.ndarray, opens: np.ndarray, n_opp: int):
        self.tables = torch.as_tensor(np.asarray(tables), dtype=torch.float32)  # [n, 4, 3] P(cooperate)
        self.opens = torch.as_tensor(np.asarray(opens), dtype=torch.float32)  # [n]
        self.n, self.n_opp = self.tables.shape[0], n_opp

    def reset(self, n: int, device) -> None:
        assert n == self.n * self.n_opp
        self.tables = self.tables.to(device)
        self.rows = torch.arange(self.n, device=device).repeat_interleave(self.n_opp)
        self.p0 = self.opens.to(device).repeat_interleave(self.n_opp)
        self.u = torch.zeros(n, dtype=torch.long, device=device)

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        if t == 0:
            return 1.0 - self.p0
        h = (2 * me[:, t - 1] + op[:, t - 1]).long()
        return 1.0 - self.tables[self.rows, h, self.u]

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        self.u = torch.clamp(self.u + a_op.long(), max=DEFECTION_LEVELS - 1)


# State features ----------------------------------------------------------------------------------

FEAT = 13


def state_features(me: Tensor, op: Tensor) -> Tensor:
    """Moves me, op [B, T] -> [B, T, FEAT]; row t is the state before the moves of round t."""
    B, T = me.shape
    dev = me.device
    me, op = me.float(), op.float()
    t = torch.arange(T, device=dev, dtype=torch.float32)
    first = (t == 0).float()[None].expand(B, T)
    j = (2 * me + op).long()
    lj = torch.zeros(B, T, 4, device=dev)
    lj[:, 1:] = F.one_hot(j[:, :-1], 4).float()
    lj2 = torch.zeros(B, T, 4, device=dev)
    if T > 2:
        lj2[:, 2:] = F.one_hot(j[:, :-2], 4).float()
    bme = torch.zeros_like(me)
    bme[:, 1:] = torch.cumsum(me, 1)[:, :-1]  # own defections before round t
    bop = torch.zeros_like(op)
    bop[:, 1:] = torch.cumsum(op, 1)[:, :-1]
    den = t.clamp(min=1)[None]
    x = torch.stack([first, bme / den, bop / den, bop.clamp(max=2) / 2.0, t[None].expand(B, T) / TURNS], -1)
    return torch.cat([x, lj, lj2], -1)


def step_features(me: Tensor, op: Tensor, t: int) -> Tensor:
    """The same state for the round about to be played; me, op [B, T] filled before t -> [B, FEAT]."""
    B = me.shape[0]
    dev = me.device
    me, op = me.float(), op.float()
    z = torch.zeros(B, device=dev)
    lj = torch.zeros(B, 4, device=dev)
    lj2 = torch.zeros(B, 4, device=dev)
    if t >= 1:
        lj[torch.arange(B, device=dev), (2 * me[:, t - 1] + op[:, t - 1]).long()] = 1.0
    if t >= 2:
        lj2[torch.arange(B, device=dev), (2 * me[:, t - 2] + op[:, t - 2]).long()] = 1.0
    bme = me[:, :t].sum(1) if t else z
    bop = op[:, :t].sum(1) if t else z
    den = max(t, 1)
    x = torch.stack(
        [
            torch.full_like(z, float(t == 0)),
            bme / den,
            bop / den,
            bop.clamp(max=2) / 2.0,
            torch.full_like(z, t / TURNS),
        ],
        -1,
    )
    return torch.cat([x, lj, lj2], -1)


# Attentive neural process ------------------------------------------------------------------------


class IPDANP(nn.Module):
    def __init__(self, d: int = 256, layers: int = 2, heads: int = 8):
        super().__init__()
        self.h, self.d = heads, d
        self.inp = nn.Sequential(nn.Linear(FEAT + 1, d), nn.GELU(), nn.Linear(d, d))
        self.sa = nn.ModuleList([SetBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.x_enc = nn.Sequential(nn.Linear(FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.dec = nn.Sequential(nn.Linear(d + FEAT, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def context(self, states: Tensor, moves: Tensor) -> tuple[Tensor, Tensor]:
        """Context points states [n, N, FEAT], moves made [n, N] -> keys and values [n, h, N, d/h]."""
        n, N, _ = states.shape
        r = self.inp(torch.cat([states, moves[..., None].float()], -1))
        for block in self.sa:
            r = block(r)
        r = self.ln(r)
        dh = self.d // self.h
        K = self.k(self.x_enc(states)).view(n, N, self.h, dh).transpose(1, 2)
        V = self.v(r).view(n, N, self.h, dh).transpose(1, 2)
        return K, V

    def read(self, ctx: tuple[Tensor, Tensor], s: Tensor) -> Tensor:
        """Query states s [n, T, FEAT] -> defect logits [n, T]."""
        K, V = ctx
        n, T, _ = s.shape
        dh = K.shape[-1]
        Q = self.q(self.x_enc(s)).view(n, T, self.h, dh).transpose(1, 2)
        r = F.scaled_dot_product_attention(Q, K, V).transpose(1, 2).reshape(n, T, self.d)
        return self.dec(torch.cat([self.o(r), s], -1))[..., 0]

    def memory(
        self, me: Tensor, op: Tensor, mask: Tensor, cap: int = 1024, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor]:
        """Records me, op [n, k, T] with valid matches mask [n, k] -> at most `cap` random context points."""
        n, k, T = me.shape
        S = state_features(me.reshape(n * k, T).float(), op.reshape(n * k, T).float()).view(n, k * T, FEAT)
        A = me.reshape(n, k * T).float()
        w = mask.float()[:, :, None].expand(n, k, T).reshape(n, k * T) + 1e-9
        idx = torch.multinomial(w, min(cap, k * T), replacement=(k * T < cap), generator=generator)
        return self.context(S.gather(1, idx[..., None].expand(-1, -1, FEAT)), A.gather(1, idx))


class IPDANPPlayer:
    """n read strategies x n_opp matches each (rows strategy-major) as one batched player."""

    def __init__(self, model: IPDANP, ctx: tuple[Tensor, Tensor], n_opp: int, greedy: bool = False):
        self.model, (self.K, self.V) = model, ctx
        self.n_opp, self.greedy = n_opp, greedy
        self.n = self.K.shape[0]

    def reset(self, n: int, device) -> None:
        assert n == self.n * self.n_opp

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        pass  # the state is read from the histories

    @torch.no_grad()
    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        m, n, mo = self.model, self.n, self.n_opp
        s = step_features(me, op, t)
        dh = self.K.shape[-1]
        Q = m.q(m.x_enc(s)).view(n, mo, m.h, dh).permute(0, 2, 1, 3)
        r = F.scaled_dot_product_attention(Q, self.K, self.V).permute(0, 2, 1, 3).reshape(n * mo, m.d)
        p = torch.sigmoid(m.dec(torch.cat([m.o(r), s], -1))[:, 0])
        return (p > 0.5).float() if self.greedy else p


def train_anp(
    data: IPDData,
    *,
    d: int = 256,
    layers: int = 2,
    heads: int = 8,
    steps: int = 12000,
    time_limit: float | None = 300.0,
    batch_size: int = 48,
    n_targets: int = 4,
    lr: float = 6e-4,
    cap: int = 1024,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> IPDANP:
    """The schedule and time budget of the PlayRead reader (training.ipd.train_reader), this model."""
    torch.manual_seed(seed)
    net = IPDANP(d, layers, heads).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    tot = 0.0
    nb = 0
    for it in range(steps):
        prog = it / steps if time_limit is None else max(it / steps, (time.time() - t0) / time_limit)
        if prog >= 1.0:
            log(f"  time budget reached at step {it}")
            break
        f = prog / 0.05 if prog < 0.05 else 0.5 * (1 + math.cos(math.pi * (prog - 0.05) / 0.95))
        for group in opt.param_groups:
            group["lr"] = lr * max(f, 0.02)
        k = int(torch.randint(1, 7, (1,), generator=g))
        b = data.batch(batch_size, k, n_targets, g)
        n, R, T = b["tgt_me"].shape
        S = state_features(b["tgt_me"].reshape(n * R, T).float(), b["tgt_op"].reshape(n * R, T).float())
        S = S.view(n, R * T, -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            ctx = net.memory(b["ctx_me"].float(), b["ctx_op"].float(), b["ctx_mask"], cap=cap)
            logit = net.read(ctx, S)
        loss = F.binary_cross_entropy_with_logits(logit.float(), b["tgt_me"].reshape(n, R * T).float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += float(loss)
        nb += 1
        if it % 500 == 0:
            log(f"  anp step {it}: bce {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)")
            tot = 0.0
            nb = 0
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


# Embedding with a pairwise readout ---------------------------------------------------------------


class IPDEncoder(nn.Module):
    """A transformer over one match, mean-pooled; a record is the mean over its valid matches."""

    def __init__(self, d: int = 64, layers: int = 2, heads: int = 4, T: int = TURNS, out: int = 32):
        super().__init__()
        self.tok = nn.Linear(4, d)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.proj = nn.Linear(d, out)

    def match(self, me: Tensor, op: Tensor) -> Tensor:
        """me, op [B, T] -> [B, out]"""
        x = torch.stack([me, op, me * op, (1 - me) * (1 - op)], -1).float()
        return self.proj(self.enc(self.tok(x) + self.pos[:, : me.shape[1]]).mean(1))

    def record(self, me: Tensor, op: Tensor, mask: Tensor | None = None) -> Tensor:
        """me, op [n, k, T] -> [n, out]"""
        n, k, T = me.shape
        e = self.match(me.reshape(n * k, T).float(), op.reshape(n * k, T).float()).view(n, k, -1)
        if mask is None:
            return e.mean(1)
        w = mask.float()[..., None]
        return (e * w).sum(1) / w.sum(1).clamp(min=1)


class ScoreReadout(nn.Module):
    """MLP([e_i, e_j]) -> score of i against j."""

    def __init__(self, d: int = 32, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, ei: Tensor, ej: Tensor) -> Tensor:
        return self.net(torch.cat([ei, ej], -1))[..., 0]


def train_record_encoder(
    me: Tensor,
    op: Tensor,
    mask: Tensor,
    rows: Sequence[int] | Tensor,
    *,
    steps: int = 4000,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> IPDEncoder:
    """Contrastive: two disjoint halves of a strategy's six probe matches must embed close (NT-Xent)."""
    torch.manual_seed(seed)
    enc = IPDEncoder().to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    rows = torch.as_tensor(rows)
    for st in range(steps):
        sel = rows[torch.randint(len(rows), (batch_size,), generator=g)]
        pi = torch.randperm(6, generator=g)
        h1, h2 = pi[:3], pi[3:]
        m1, m2 = mask[sel][:, h1], mask[sel][:, h2]
        keep = (m1.sum(1) > 0) & (m2.sum(1) > 0)
        if keep.sum() < 4:
            continue
        sel = sel[keep.cpu()]
        e1 = enc.record(me[sel][:, h1], op[sel][:, h1], mask[sel][:, h1])
        e2 = enc.record(me[sel][:, h2], op[sel][:, h2], mask[sel][:, h2])
        loss = nt_xent(e1, e2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st % 500 == 0 or st == steps - 1:
            log(f"  encoder step {st}: nt-xent {float(loss):.3f}")
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.eval()


def fit_score_readout(
    ei: Tensor,
    ej: Tensor,
    y: Tensor,
    *,
    steps: int = 6000,
    batch_size: int = 16384,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> ScoreReadout:
    """Mean squared error on observed scores y of pairs with embeddings ei, ej."""
    torch.manual_seed(seed)
    ro = ScoreReadout(ei.shape[1]).to(device)
    opt = torch.optim.Adam(ro.parameters(), lr=1e-3)
    gb = torch.Generator(device=device).manual_seed(seed)
    for st in range(steps):
        b = torch.randint(len(y), (min(batch_size, len(y)),), device=device, generator=gb)
        loss = ((ro(ei[b], ej[b]) - y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st % 1000 == 0 or st == steps - 1:
            log(f"  readout step {st}: mse {float(loss):.4f}")
    for p in ro.parameters():
        p.requires_grad_(False)
    return ro
