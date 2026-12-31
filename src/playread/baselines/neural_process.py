"""Neural-process readers, trained on the population and applied to new records without fitting.

CNP   conditional neural process: the record's steps are encoded and mean-pooled into one vector, and an
      MLP decodes the action from the vector and the current state.
ANP   attentive neural process, deterministic path (Kim et al. 2019): recorded steps attend to each
      other as a set, and the current state reads them with cross-attention.

Both are Markov in the live match and are trained with mean squared error on target episodes, with
optional interactive imitation. Play uses the mean action.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.data.hill import Record
from playread.games.hill import ACTION_DIM, STATE_FEATURES
from playread.training.interactive import InteractiveImitation, mixture_rollout

logger = logging.getLogger(__name__)
STATE_DIM = len(STATE_FEATURES)


def _mlp(d_in: int, d_hidden: int, d_out: int, n_hidden: int) -> nn.Sequential:
    layers = [nn.Linear(d_in, d_hidden), nn.GELU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(d_hidden, d_hidden), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(d_hidden, d_out))


class CNP(nn.Module):
    """Encoder: mean over recorded steps of MLP([s, a]). Decoder: MLP([r, s]) -> action.

    `depth` sets the hidden layers of both MLPs (by default one in the encoder and two in the decoder).
    """

    def __init__(self, d: int = 64, depth: int | None = None, state_dim: int = STATE_DIM):
        super().__init__()
        self.enc = _mlp(state_dim + ACTION_DIM, d, d, 1 if depth is None else depth)
        self.dec = _mlp(d + state_dim, d, ACTION_DIM, 2 if depth is None else depth)

    def embed(self, states: Tensor, actions: Tensor) -> Tensor:
        """states [n, N, F], actions [n, N, 2] -> r [n, d]"""
        return self.enc(torch.cat([states, actions], -1)).mean(1)

    def forward(self, r: Tensor, states: Tensor) -> Tensor:
        """r [n, d], states [n, M, F] -> actions [n, M, 2]"""
        return self.dec(torch.cat([r[:, None].expand(-1, states.shape[1], -1), states], -1))


class CNPPolicy:
    """Plays with one embedding per match, r [B, d] (or one shared embedding [d])."""

    def __init__(self, model: CNP, r: Tensor):
        self.model, self.r = model, r

    def reset(self, batch_size: int, device) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        r = self.r if self.r.dim() == 2 else self.r[None].expand(s.shape[0], -1)
        return self.model(r, s[:, None])[:, 0]

    def observe(self, *args) -> None:
        pass


def train_cnp(
    records: Record,
    targets: Record,
    rows: Sequence[int],
    *,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
    record_sizes: Sequence[int] | None = None,
    d: int = 64,
    depth: int | None = None,
    interactive: InteractiveImitation | None = None,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> CNP:
    """Train a CNP on the given rows. With `record_sizes`, each batch's record holds a number of
    episodes drawn from it; otherwise the whole record."""
    torch.manual_seed(seed)
    model = CNP(d, depth, records["state"].shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rows = torch.tensor(rows)
    g = torch.Generator().manual_seed(seed)
    Sc, Ac, St, At = records["state"], records["action"], targets["state"], targets["action"]
    for epoch in range(epochs):
        perm = rows[torch.randperm(len(rows), generator=g)]
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            if record_sizes is None:
                r = model.embed(Sc[sel].flatten(1, 2).to(device), Ac[sel].flatten(1, 2).to(device))
            else:
                k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
                ctx = torch.randperm(Sc.shape[1], generator=g)[:k]
                r = model.embed(Sc[sel][:, ctx].flatten(1, 2).to(device), Ac[sel][:, ctx].flatten(1, 2).to(device))
            loss = ((model(r, St[sel].flatten(1, 2).to(device)) - At[sel].flatten(1, 2).to(device)) ** 2).mean()
            if interactive is not None:
                cfg = interactive
                with torch.no_grad():
                    s_on, _, _, labels = mixture_rollout(
                        CNPPolicy(model, r.detach().repeat(cfg.copies, 1)), cfg, sel, cfg.beta(epoch, epochs),
                        g, cfg.draw_condition(g), device,
                    )  # fmt: skip
                loss = loss + ((model(r, s_on.flatten(1, 2)) - labels.flatten(1, 2)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            n_batches += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            log(f"cnp epoch {epoch}: mse {total / n_batches:.4f}")
    model.requires_grad_(False)
    return model


def cnp_embed(model: CNP, states: Tensor, actions: Tensor) -> Tensor:
    """One strategy's record (states [R, T, F], actions [R, T, 2]) -> embedding [d]."""
    with torch.no_grad():
        return model.embed(states.reshape(1, -1, states.shape[-1]), actions.reshape(1, -1, ACTION_DIM))[0]


class SetBlock(nn.Module):
    """Pre-norm transformer block without positions, for a set of points."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.ln1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln2, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x: Tensor) -> Tensor:
        n, N, d = x.shape
        q, k, v = [t.view(n, N, self.h, d // self.h).transpose(1, 2) for t in self.qkv(self.ln1(x)).split(d, -1)]
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, N, d))
        return x + self.mlp(self.ln2(x))


class ANP(nn.Module):
    def __init__(self, d: int = 256, layers: int = 2, heads: int = 8, state_dim: int = STATE_DIM):
        super().__init__()
        self.h = heads
        self.inp = nn.Sequential(nn.Linear(state_dim + ACTION_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.sa = nn.ModuleList([SetBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.x_enc = nn.Sequential(nn.Linear(state_dim, d), nn.GELU(), nn.Linear(d, d))  # context and target states
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.dec = nn.Sequential(
            nn.Linear(d + state_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, ACTION_DIM)
        )

    def context(self, states: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        """Context points states [n, N, F], actions [n, N, 2] -> attention keys and values [n, h, N, d/h]."""
        n, N, _ = states.shape
        r = self.inp(torch.cat([states, actions], -1))
        for block in self.sa:
            r = block(r)
        r = self.ln(r)
        dh = r.shape[-1] // self.h
        keys = self.k(self.x_enc(states)).view(n, N, self.h, dh).transpose(1, 2)
        values = self.v(r).view(n, N, self.h, dh).transpose(1, 2)
        return keys, values

    def read(self, ctx: tuple[Tensor, Tensor], s: Tensor) -> Tensor:
        """Context of n strategies, target states s [n, T, F] -> actions [n, T, 2]."""
        keys, values = ctx
        n, T, _ = s.shape
        dh = keys.shape[-1]
        q = self.q(self.x_enc(s)).view(n, T, self.h, dh).transpose(1, 2)
        r = F.scaled_dot_product_attention(q, keys, values).transpose(1, 2).reshape(n, T, -1)
        return self.dec(torch.cat([self.o(r), s], -1))


class ANPPolicy:
    """Plays n strategies at once; batch row b is strategy b % n."""

    def __init__(self, model: ANP, ctx: tuple[Tensor, Tensor]):
        self.model, self.ctx, self.n = model, ctx, ctx[0].shape[0]

    def reset(self, batch_size: int, device) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        B = s.shape[0]
        x = s.view(B // self.n, self.n, -1).transpose(0, 1)  # the copies of a strategy are its queries
        return self.model.read(self.ctx, x).transpose(0, 1).reshape(B, -1)

    def observe(self, *args) -> None:
        pass


def context_points(
    states: Tensor, actions: Tensor, max_points: int, generator: torch.Generator | None
) -> tuple[Tensor, Tensor]:
    """Episodes [n, k, T, ...] -> at most `max_points` recorded steps per strategy, the same random
    steps for every row."""
    n, k, T, F_ = states.shape
    states, actions = states.reshape(n, k * T, F_), actions.reshape(n, k * T, -1)
    if k * T > max_points:
        pick = torch.randperm(k * T, generator=generator)[:max_points]
        states, actions = states[:, pick], actions[:, pick]
    return states, actions


def train_anp(
    records: Record,
    targets: Record,
    rows: Sequence[int],
    *,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 0,
    record_sizes: Sequence[int] = (1, 2, 3, 6, 12, 18),
    max_points: int = 1024,
    d: int = 256,
    layers: int = 2,
    heads: int = 8,
    interactive: InteractiveImitation | None = None,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> ANP:
    torch.manual_seed(seed)
    model = ANP(d, layers, heads, records["state"].shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(rows) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    rows = torch.tensor(rows)
    g = torch.Generator().manual_seed(seed)
    Sc, Ac, St, At = records["state"], records["action"], targets["state"], targets["action"]
    for epoch in range(epochs):
        perm = rows[torch.randperm(len(rows), generator=g)]
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
            ctx_idx = torch.randperm(Sc.shape[1], generator=g)[:k]
            cs, ca = context_points(Sc[sel][:, ctx_idx], Ac[sel][:, ctx_idx], max_points, g)
            ctx = model.context(cs.to(device), ca.to(device))
            loss = ((model.read(ctx, St[sel].flatten(1, 2).to(device)) - At[sel].flatten(1, 2).to(device)) ** 2).mean()
            if interactive is not None:
                cfg = interactive
                ctx_d = tuple(c.detach() for c in ctx)
                with torch.no_grad():
                    s_on, _, _, labels = mixture_rollout(
                        ANPPolicy(model, ctx_d),
                        cfg,
                        sel,
                        cfg.beta(epoch, epochs),
                        g,
                        cfg.draw_condition(g),
                        device,
                    )
                loss = loss + ((model.read(ctx, s_on.flatten(1, 2)) - labels.flatten(1, 2)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
            n_batches += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            log(f"anp epoch {epoch}: mse {total / n_batches:.4f}")
    model.requires_grad_(False)
    return model.eval()


def anp_context(
    model: ANP, states: Tensor, actions: Tensor, max_points: int, seed: int, device: torch.device | str, chunk: int = 25
) -> tuple[Tensor, Tensor]:
    """Records [n, k, T, ...] -> ANP context of n strategies, with context points drawn from `seed`."""
    cs, ca = context_points(states, actions, max_points, torch.Generator().manual_seed(seed))
    keys, values = [], []
    with torch.no_grad():
        for c0 in range(0, cs.shape[0], chunk):
            k, v = model.context(cs[c0 : c0 + chunk].to(device), ca[c0 : c0 + chunk].to(device))
            keys.append(k)
            values.append(v)
    return torch.cat(keys), torch.cat(values)
