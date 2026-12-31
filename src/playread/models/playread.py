"""PlayRead: an in-context imitation policy with a retrieval memory.

The memory is built once from a strategy's record, without fitting anything per strategy. For every
recorded episode and every anchor step tau (each `stride` steps):

    key    what led to that moment: the `window` steps before tau and the condition
    value  what happened next: the window before tau followed by the `lookahead` steps from tau

At step t of a live match the policy queries the memory with its own last `window` steps, reads the
values with factorized cross-attention, and adds the read and the mean of all values to the input of a
causal transformer over the match so far. A Gaussian head gives the action.

Keys are factorized into parts that are matched separately and summed in the attention score:
"split3" (condition / opponent features / own features), "relational" (condition / the whole window)
or "flat" (one key over the window and the condition).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from playread.games.hill import ACTION_DIM, STATE_FEATURES
from playread.models.layers import CausalTransformer, WindowEncoder

KEY_PARTS = {"split3": 3, "relational": 2, "flat": 1}
Memory = tuple[list[Tensor], Tensor]  # (key parts [n, M, dk] each, values [n, M, d])


@dataclass(frozen=True)
class TokenLayout:
    """Feature indices of a step token [state, own action, opponent action]."""

    state_dim: int = len(STATE_FEATURES)

    @property
    def dim(self) -> int:
        return self.state_dim + 2 * ACTION_DIM

    @property
    def condition(self) -> list[int]:
        return [STATE_FEATURES.index("damping"), STATE_FEATURES.index("wind")]

    @property
    def own_action(self) -> list[int]:
        return [self.state_dim, self.state_dim + 1]

    @property
    def opp_action(self) -> list[int]:
        return [self.state_dim + 2, self.state_dim + 3]

    @property
    def opponent(self) -> list[int]:
        names = ("opp_x", "opp_y", "opp_vx", "opp_vy", "opp_hill_dist")
        return [STATE_FEATURES.index(f) for f in names] + self.opp_action

    @property
    def own(self) -> list[int]:
        names = ("my_x", "my_y", "my_vx", "my_vy", "hill_dx", "hill_dy", "my_hill_dist", "t_frac")
        return [STATE_FEATURES.index(f) for f in names] + self.own_action


def tokens(state: Tensor, own_action: Tensor, opp_action: Tensor) -> Tensor:
    return torch.cat([state, own_action, opp_action], -1)


def past_windows(x: Tensor, length: int) -> Tensor:
    """x [B, T, D] -> [B, T, length, D]: for each t, the `length` tokens before t, zero-padded."""
    B, T, D = x.shape
    padded = torch.cat([x.new_zeros(B, length, D), x], 1)
    return padded.unfold(1, length, 1)[:, :T].permute(0, 1, 3, 2)


class FactorizedCrossAttention(nn.Module):
    """Multi-head cross-attention whose score sums the scaled dot products of several key parts."""

    def __init__(self, n_parts: int, dk: int, d: int, heads: int = 4):
        super().__init__()
        self.n_parts, self.h, self.dk, self.d = n_parts, heads, dk, d
        self.q = nn.ModuleList([nn.Linear(dk, dk) for _ in range(n_parts)])
        self.k = nn.ModuleList([nn.Linear(dk, dk) for _ in range(n_parts)])
        self.v, self.o = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, q: list[Tensor], k: list[Tensor], v: Tensor) -> tuple[Tensor, Tensor]:
        """q parts [B, Tq, dk], k parts [B, M, dk], v [B, M, d] -> read [B, Tq, d], attention [B, h, Tq, M]."""
        B, Tq, _ = q[0].shape
        M, dh = v.shape[1], self.dk // self.h
        score = 0
        for f in range(self.n_parts):
            Q = self.q[f](q[f]).view(B, Tq, self.h, dh).transpose(1, 2)
            K = self.k[f](k[f]).view(B, M, self.h, dh).transpose(1, 2)
            score = score + Q @ K.transpose(-1, -2)
        attn = torch.softmax(score / math.sqrt(dh * self.n_parts), -1)
        V = self.v(v).view(B, M, self.h, self.d // self.h).transpose(1, 2)
        read = (attn @ V).transpose(1, 2).reshape(B, Tq, self.d)
        return self.o(read), attn


class PlayRead(nn.Module):
    """The PlayRead reader and policy.

    Args:
        window: steps before a moment that its key (and a live query) is computed from.
        lookahead: steps after a moment stored in its value.
        stride: steps between anchors of the memory.
        d: width of the model; dk: width of each key part.
        keys: key factorization, one of KEY_PARTS.
        value_future: store the lookahead in the values (False keeps only the past window).
        layers, heads: size of the causal transformer over the live match.
        max_len: longest match the positional embedding covers.
        own_actions: let live inputs and keys see the strategy's own past actions.
        retrieval: read the memory with cross-attention (False keeps only the mean value).
        live_history: condition on the live match so far (False sees the current state only, window 1).
        max_moments: keep at most this many moments per strategy, chosen at random, when building a memory.
        state_dim: size of a state.
    """

    def __init__(
        self,
        window: int = 10,
        lookahead: int = 10,
        stride: int = 5,
        d: int = 64,
        dk: int = 32,
        keys: str = "split3",
        value_future: bool = True,
        layers: int = 2,
        heads: int = 4,
        max_len: int = 100,
        own_actions: bool = True,
        retrieval: bool = True,
        live_history: bool = True,
        max_moments: int | None = None,
        state_dim: int = len(STATE_FEATURES),
    ):
        super().__init__()
        if keys not in KEY_PARTS:
            raise ValueError(f"keys must be one of {list(KEY_PARTS)}")
        if not live_history and window != 1:
            raise ValueError("without the live history, keys see the current step only (window=1)")
        self.window, self.lookahead, self.stride, self.d = window, lookahead, stride, d
        self.key_mode, self.value_future = keys, value_future
        self.own_actions, self.retrieval, self.live_history = own_actions, retrieval, live_history
        self.max_moments = max_moments
        self.layout = layout = TokenLayout(state_dim)
        n_cond = len(layout.condition)

        if keys == "split3":
            self.k_sit = nn.Sequential(nn.Linear(n_cond, d), nn.GELU(), nn.Linear(d, dk))
            self.k_opp = WindowEncoder(len(layout.opponent), dk, d, max_len=window)
            self.k_own = WindowEncoder(len(layout.own), dk, d, max_len=window)
        elif keys == "relational":
            self.k_sit = nn.Sequential(nn.Linear(n_cond, d), nn.GELU(), nn.Linear(d, dk))
            self.k_int = WindowEncoder(layout.dim, dk, d, max_len=window)
        else:
            self.k_all = WindowEncoder(layout.dim + n_cond, dk, d, max_len=window)
        segments = [window, lookahead] if value_future else [window]
        self.val = WindowEncoder(layout.dim + n_cond, d, d, max_len=window + lookahead, segments=segments)
        self.xattn = FactorizedCrossAttention(KEY_PARTS[keys], dk, d, heads)
        self.gpt = CausalTransformer(layout.dim, d, layers, heads, max_len)
        self.r_proj, self.c_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.head = nn.Linear(d, 2 * ACTION_DIM)
        with torch.no_grad():
            self.head.bias[ACTION_DIM:].fill_(-1.6)  # small initial action noise

    def keys(self, w: Tensor, cond: Tensor) -> list[Tensor]:
        """Key parts of windows w [..., L, token] under conditions cond [..., 2] -> list of [..., dk]."""
        if not self.own_actions:
            own = self.layout.own_action
            w = torch.cat([w[..., : own[0]], torch.zeros_like(w[..., own[0] : own[-1] + 1]), w[..., own[-1] + 1 :]], -1)
        if self.key_mode == "split3":
            return [self.k_sit(cond), self.k_opp(w[..., self.layout.opponent]), self.k_own(w[..., self.layout.own])]
        if self.key_mode == "relational":
            return [self.k_sit(cond), self.k_int(w)]
        return [self.k_all(torch.cat([w, cond.unsqueeze(-2).expand(*w.shape[:-1], cond.shape[-1])], -1))]

    def state_only(self, x: Tensor) -> Tensor:
        """Tokens with their actions zeroed."""
        sd = self.layout.state_dim
        return torch.cat([x[..., :sd], torch.zeros_like(x[..., sd:])], -1)

    def memory(
        self, state: Tensor, own_action: Tensor, opp_action: Tensor, generator: torch.Generator | None = None
    ) -> Memory:
        """Memory of n records of R episodes each: state [n, R, T, F] -> (key parts, values) over M moments."""
        n, R, T, F = state.shape
        x = tokens(state, own_action, opp_action).reshape(n * R, T, -1)
        anchors = torch.arange(0, T - self.lookahead + 1, self.stride, device=state.device)
        n_moments = R * anchors.numel()
        keep = None
        if self.max_moments is not None and n_moments > self.max_moments:
            keep = torch.randperm(n_moments, generator=generator)[: self.max_moments].sort().values.to(state.device)

        def at_moments(z: Tensor) -> Tensor:  # [n R, T, ...] -> [n, M, ...]
            z = z[:, anchors].reshape(n, n_moments, *z.shape[2:])
            return z if keep is None else z[:, keep]

        past = at_moments(past_windows(x, self.window))
        cond = at_moments(state.reshape(n * R, T, F)[..., self.layout.condition])
        k = self.keys(past if self.live_history else self.state_only(at_moments(x[:, :, None])), cond)
        if self.value_future:
            future = at_moments(x.unfold(1, self.lookahead, 1).permute(0, 1, 3, 2))
            w = torch.cat([past, future], -2)
        else:
            w = past
        v = self.val(torch.cat([w, cond.unsqueeze(-2).expand(*w.shape[:-1], cond.shape[-1])], -1))
        return k, v

    def live_tokens(self, state: Tensor, own_action: Tensor, opp_action: Tensor) -> Tensor:
        """Inputs of the causal transformer: [s_t, a_{t-1}, a_{t-1}^opp], zero actions at t = 0."""
        z = torch.zeros_like(own_action[..., :1, :])
        own = torch.cat([z, own_action[..., :-1, :]], -2) if self.own_actions else torch.zeros_like(own_action)
        return torch.cat([state, own, torch.cat([z, opp_action[..., :-1, :]], -2)], -1)

    def forward(
        self, memory: Memory, state: Tensor, own_action: Tensor, opp_action: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Teacher-forced action distribution on episodes of the strategies in `memory`.

        state [n, E, T, F] -> mean and log std [n, E, T, 2], and the mean attention entropy.
        """
        key_parts, values = memory
        n, E, T, F = state.shape
        A = ACTION_DIM
        s, a, o = state.reshape(n * E, T, F), own_action.reshape(n * E, T, A), opp_action.reshape(n * E, T, A)
        x = tokens(s, a, o)
        q = self.keys(
            past_windows(x, self.window) if self.live_history else self.state_only(x[:, :, None]),
            s[..., self.layout.condition],
        )
        k = [p.repeat_interleave(E, 0) for p in key_parts]
        v = values.repeat_interleave(E, 0)
        read, attn = self.xattn(q, k, v)
        if not self.retrieval:
            read = torch.zeros_like(read)
        extra = self.r_proj(read) + self.c_proj(v.mean(1, keepdim=True))
        if self.live_history:
            h = self.gpt(self.live_tokens(s, a, o), extra=extra)
        else:  # every step on its own, at position 0
            now = self.state_only(x)
            h = self.gpt(now.reshape(n * E * T, 1, -1), extra=extra.expand(n * E, T, -1).reshape(n * E * T, 1, -1))
            h = h.view(n * E, T, -1)
        out = self.head(h)
        mu, log_std = out[..., :A], out[..., A:].clamp(-4.0, 1.0)
        entropy = -(attn * torch.log(attn + 1e-9)).sum(-1).mean()
        return mu.view(n, E, T, A), log_std.view(n, E, T, A), entropy

    def player(self, memory: Memory, deterministic: bool = False) -> PlayReadPlayer:
        return PlayReadPlayer(self, memory, deterministic)

    def rollout_player(self, memory: Memory, copies: int) -> PlayReadPlayer:
        """Player for the interactive-imitation matches of training: `copies` detached copies of the memory."""
        return PlayReadPlayer(self, repeat_memory(([p.detach() for p in memory[0]], memory[1].detach()), copies))


class PlayReadPlayer:
    """PlayRead as a policy in the simulator. The causal transformer runs one token per step with a KV
    cache, so a match costs one forward pass per step."""

    def __init__(self, model: PlayRead, memory: Memory, deterministic: bool = False):
        self.model, self.deterministic = model, deterministic
        self.key_parts, self.values = memory
        self.identity = model.c_proj(self.values.mean(1))

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        m = self.model
        self.caches = [dict() for _ in m.gpt.blocks]
        self.buffer = torch.zeros(batch_size, m.window, m.layout.dim, device=device)
        self.prev_own = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.prev_opp = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.t = 0
        self.seat = None
        self.last_state = None

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        m = self.model
        self.seat, self.last_state = seat, s
        now = torch.cat([s, torch.zeros(s.shape[0], 2 * ACTION_DIM, device=s.device)], -1)
        query = self.buffer[:, None] if m.live_history else now[:, None, None]
        read, _ = m.xattn(m.keys(query, s[:, None, m.layout.condition]), self.key_parts, self.values)
        if not m.retrieval:
            read = torch.zeros_like(read)
        extra = m.r_proj(read[:, 0]) + self.identity
        prev_own = self.prev_own if m.own_actions else torch.zeros_like(self.prev_own)
        if m.live_history:
            h = m.gpt.step(torch.cat([s, prev_own, self.prev_opp], -1), extra, self.caches, self.t)
        else:
            h = m.gpt.step(now, extra, [dict() for _ in m.gpt.blocks], 0)
        out = m.head(h)
        mu, log_std = out[:, :ACTION_DIM], out[:, ACTION_DIM:].clamp(-4.0, 1.0)
        return mu if self.deterministic else mu + torch.exp(log_std) * torch.randn_like(mu)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        own, opp = (action_a, action_b) if self.seat == 0 else (action_b, action_a)
        x = torch.cat([self.last_state, own, opp], -1)
        self.buffer = torch.cat([self.buffer[:, 1:], x[:, None]], 1)
        self.prev_own, self.prev_opp = own, opp
        self.t += 1


def repeat_memory(memory: Memory, n: int) -> Memory:
    """Tile a memory n times along the batch, block order (all strategies, then all again)."""
    key_parts, values = memory
    return [p.repeat(n, 1, 1) for p in key_parts], values.repeat(n, 1, 1)
