"""Strategies to search against, played in strategy-major batches.

Every class holds n strategies and returns a policy for a batch in which the i-th requested strategy plays
`copies` consecutive rows (see `opponent.Targets`). The original strategies give the oracle search and the
verification; the readers give the search against an inferred policy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.baselines.neural_process import ANP
from playread.games.hill import ACTION_DIM, HillPolicy
from playread.models.context_window import ContextWindowPlayer, ContextWindowReader, PromptCache
from playread.models.playread import Memory, PlayRead
from playread.models.prompt_dt import PromptDT, PromptDTPlayer
from playread.search.opponent import params_tensor, scripted_policy


class ScriptedTargets:
    """The original scripted strategies."""

    def __init__(self, params: Sequence[dict], device: torch.device | str, chunk: int = 32768):
        self.x, self.device, self.chunk = params_tensor(params), device, chunk

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy:
        return scripted_policy(self.x[list(rows)].repeat_interleave(copies, 0), self.device)


class PlayReadTargets:
    """PlayRead policies of n strategies read from their memories.

    The memory's keys and values are projected once per strategy, not once per batch row, and the causal
    transformer runs on a preallocated KV cache. The actions equal those of `PlayReadPlayer`.
    """

    def __init__(self, model: PlayRead, memory: Memory, deterministic: bool = False, chunk: int = 4096):
        key_parts, values = memory
        xa = model.xattn
        n, M, _ = values.shape
        self.model, self.deterministic, self.chunk, self.device = model, deterministic, chunk, values.device
        self.heads, self.dk_head, self.dv_head = xa.h, xa.dk // xa.h, xa.d // xa.h
        with torch.no_grad():
            self.keys = [
                xa.k[f](key_parts[f]).view(n, M, self.heads, self.dk_head).transpose(1, 2) for f in range(xa.n_parts)
            ]  # [n, h, M, dk / h]
            self.values = xa.v(values).view(n, M, self.heads, self.dv_head).transpose(1, 2)  # [n, h, M, d / h]
            self.identity = model.c_proj(values.mean(1))  # [n, d]

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy:
        return _PlayReadBlockPlayer(self, rows, copies)


class _PlayReadBlockPlayer:
    def __init__(self, targets: PlayReadTargets, rows: Sequence[int], copies: int):
        idx = torch.as_tensor(list(rows), device=targets.device)
        self.targets, self.model, self.g, self.copies = targets, targets.model, len(rows), copies
        self.keys = [k[idx] for k in targets.keys]
        self.values = targets.values[idx]
        self.identity = targets.identity[idx].repeat_interleave(copies, 0)

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size != self.g * self.copies:
            raise ValueError("the batch must hold `copies` rows of every strategy")
        m = self.model
        T = m.gpt.pos.shape[1]
        self.cache_k = [torch.zeros(batch_size, b.h, T, b.d // b.h, device=device) for b in m.gpt.blocks]
        self.cache_v = [torch.zeros_like(x) for x in self.cache_k]
        self.buffer = torch.zeros(batch_size, m.window, m.layout.dim, device=device)
        self.prev_own = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.prev_opp = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.t = 0
        self.seat = None
        self.last_state = None

    def _read(self, query: list[Tensor]) -> Tensor:
        xa, g, R, h, dh = self.model.xattn, self.g, self.copies, self.targets.heads, self.targets.dk_head
        score = 0
        for f in range(xa.n_parts):
            Q = xa.q[f](query[f][:, 0]).view(g, R, h, dh).transpose(1, 2)  # [g, h, R, dk / h]
            score = score + Q @ self.keys[f].transpose(-1, -2)  # [g, h, R, M]
        attn = torch.softmax(score / math.sqrt(dh * xa.n_parts), -1)
        return xa.o((attn @ self.values).transpose(1, 2).reshape(g * R, -1))

    def _transformer_step(self, x_t: Tensor, extra_t: Tensor) -> Tensor:
        gpt, t = self.model.gpt, self.t
        h = gpt.inp(x_t)[:, None] + gpt.pos[:, t : t + 1] + extra_t[:, None]
        for i, block in enumerate(gpt.blocks):
            B, _, d = h.shape
            q, k, v = [
                z.view(B, 1, block.h, d // block.h).transpose(1, 2) for z in block.qkv(block.ln1(h)).split(d, -1)
            ]
            self.cache_k[i][:, :, t : t + 1] = k
            self.cache_v[i][:, :, t : t + 1] = v
            y = F.scaled_dot_product_attention(q, self.cache_k[i][:, :, : t + 1], self.cache_v[i][:, :, : t + 1])
            h = h + block.proj(y.transpose(1, 2).reshape(B, 1, d))
            h = h + block.mlp(block.ln2(h))
        return gpt.ln(h)[:, 0]

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        m = self.model
        self.seat, self.last_state = seat, s
        now = torch.cat([s, torch.zeros(s.shape[0], 2 * ACTION_DIM, device=s.device)], -1)
        query = m.keys(self.buffer[:, None] if m.live_history else now[:, None, None], s[:, None, m.layout.condition])
        read = self._read(query)
        if not m.retrieval:
            read = torch.zeros_like(read)
        extra = m.r_proj(read) + self.identity
        prev_own = self.prev_own if m.own_actions else torch.zeros_like(self.prev_own)
        if m.live_history:
            h = self._transformer_step(torch.cat([s, prev_own, self.prev_opp], -1), extra)
        else:
            h = m.gpt.step(now, extra, [dict() for _ in m.gpt.blocks], 0)
        out = m.head(h)
        mu, log_std = out[:, :ACTION_DIM], out[:, ACTION_DIM:].clamp(-4.0, 1.0)
        return mu if self.targets.deterministic else mu + torch.exp(log_std) * torch.randn_like(mu)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        own, opp = (action_a, action_b) if self.seat == 0 else (action_b, action_a)
        x = torch.cat([self.last_state, own, opp], -1)
        self.buffer = torch.cat([self.buffer[:, 1:], x[:, None]], 1)
        self.prev_own, self.prev_opp = own, opp
        self.t += 1


def mlp_forward(weights: list[Tensor], x: Tensor) -> Tensor:
    """n stacked two-hidden-layer GELU MLPs, weights [W1, b1, W2, b2, W3, b3] with a leading strategy
    axis, on inputs x [n, N, F] -> [n, N, out]."""
    h = F.gelu(x @ weights[0].transpose(1, 2) + weights[1][:, None])
    h = F.gelu(h @ weights[2].transpose(1, 2) + weights[3][:, None])
    return h @ weights[4].transpose(1, 2) + weights[5][:, None]


def fit_bc_batched(
    states: Tensor,
    actions: Tensor,
    hidden: int = 64,
    steps: int = 300,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> list[Tensor]:
    """`baselines.bc.fit_bc` for n strategies at once: states [n, R, T, F], actions [n, R, T, 2] -> stacked
    weights for `mlp_forward`.

    Every strategy starts from the network `fit_bc` initializes with `seed`, and the loss is the sum of
    the per-strategy mean squared errors. AdamW acts elementwise, so each strategy gets the fit `fit_bc`
    would give it. The global random state is left untouched.
    """
    n, state_dim = states.shape[0], states.shape[-1]
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        init = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, ACTION_DIM)
        )
    weights = [nn.Parameter(p.detach().to(device)[None].repeat(n, *[1] * p.dim())) for p in init.parameters()]
    x = states.reshape(n, -1, state_dim).to(device)
    y = actions.reshape(n, -1, ACTION_DIM).to(device)
    opt = torch.optim.AdamW(weights, lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((mlp_forward(weights, x) - y) ** 2).mean((1, 2)).sum()
        loss.backward()
        opt.step()
    return [w.detach() for w in weights]


class BCTargets:
    """Behavioral-cloning MLPs of n strategies, stacked as `fit_bc_batched` returns them."""

    def __init__(self, weights: list[Tensor], chunk: int = 16384):
        self.weights, self.chunk, self.device = weights, chunk, weights[0].device

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy:
        return _MLPBlockPlayer([w[list(rows)] for w in self.weights], copies)


class _MLPBlockPlayer:
    def __init__(self, weights: list[Tensor], copies: int):
        self.weights, self.copies = weights, copies

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        return mlp_forward(self.weights, s.view(self.weights[0].shape[0], self.copies, -1)).reshape(-1, ACTION_DIM)

    def observe(self, *args) -> None:
        pass


class ANPTargets:
    """Attentive neural process policies of n strategies from their contexts (`anp_context`)."""

    def __init__(self, model: ANP, context: tuple[Tensor, Tensor], chunk: int = 4096):
        self.model, self.context, self.chunk, self.device = model, context, chunk, context[0].device

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy:
        idx = torch.as_tensor(list(rows), device=self.device)
        return _ANPBlockPlayer(self.model, tuple(c[idx] for c in self.context), copies)


class _ANPBlockPlayer:
    def __init__(self, model: ANP, context: tuple[Tensor, Tensor], copies: int):
        self.model, self.context, self.copies = model, context, copies

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        s = s.view(self.context[0].shape[0], self.copies, -1)
        return self.model.read(self.context, s).reshape(-1, ACTION_DIM)

    def observe(self, *args) -> None:
        pass


class _CopyMajor:
    """Runs a player whose batch row b plays copy b // g of strategy b % g on a strategy-major batch."""

    def __init__(self, player: HillPolicy, g: int, copies: int):
        self.player, self.g, self.copies = player, g, copies
        b = torch.arange(g * copies)
        self.to_inner = (b % g) * copies + b // g
        self.to_outer = torch.empty_like(self.to_inner)
        self.to_outer[self.to_inner] = b

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size != self.g * self.copies:
            raise ValueError("the batch must hold `copies` rows of every strategy")
        self.to_inner, self.to_outer = self.to_inner.to(device), self.to_outer.to(device)
        self.player.reset(batch_size, device)

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        return self.player(s[self.to_inner], seat)[self.to_outer]

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        i = self.to_inner
        self.player.observe(action_a[i], action_b[i], pos_a[i], pos_b[i])


class ContextWindowTargets:
    """Context-window policies of n strategies from their prompts."""

    def __init__(self, model: ContextWindowReader, cache: PromptCache, deterministic: bool = False, chunk: int = 4096):
        self.model, self.cache, self.deterministic, self.chunk = model, cache, deterministic, chunk

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy:
        idx = list(rows)
        cache = [(k[idx], v[idx]) for k, v in self.cache]
        return _CopyMajor(ContextWindowPlayer(self.model, cache, self.deterministic), len(idx), copies)


class PromptDTTargets:
    """Prompt-DT policies of n strategies from their prompts and target returns."""

    def __init__(self, model: PromptDT, cache: PromptCache, target: Tensor, chunk: int = 4096):
        self.model, self.cache, self.target, self.chunk = model, cache, target, chunk

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy:
        idx = list(rows)
        cache = [(k[idx], v[idx]) for k, v in self.cache]
        return _CopyMajor(PromptDTPlayer(self.model, cache, self.target[idx]), len(idx), copies)
