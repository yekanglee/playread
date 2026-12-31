"""Hybrid reader: PlayRead's memory of moments and the raw record in the context, together.

Reading a record builds both the PlayRead memory (one moment every `stride` steps) and a prompt of up to
`max_steps` recorded steps, as in the context-window reader. At each live step the token
[s_t, a_{t-1}, a_{t-1}^opp] gets the memory read and the mean memory value added to it, and then attends,
in every layer, to the prompt and causally to the match so far.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.games.hill import ACTION_DIM, STATE_FEATURES
from playread.models.context_window import PromptBlock, PromptCache, attend_live, prompt_steps, step_live
from playread.models.playread import PlayRead, past_windows, tokens

HybridMemory = tuple[list[Tensor], Tensor, PromptCache]


class HybridReader(PlayRead):
    def __init__(
        self,
        window: int = 1,
        lookahead: int = 10,
        stride: int = 5,
        d: int = 128,
        dk: int = 64,
        layers: int = 4,
        heads: int = 4,
        max_len: int = 100,
        max_steps: int = 1024,
        own_actions: bool = True,
        state_dim: int = len(STATE_FEATURES),
    ):
        super().__init__(
            keys="flat", window=window, lookahead=lookahead, stride=stride, d=d, dk=dk, layers=1, heads=heads,
            max_len=max_len, own_actions=own_actions, state_dim=state_dim,
        )  # fmt: skip
        del self.gpt  # the live match runs through the prompt blocks below
        token_dim = self.layout.dim
        self.p_in, self.l_in = nn.Linear(token_dim, d), nn.Linear(token_dim, d)
        self.pos = nn.Parameter(torch.zeros(max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.typ = nn.Parameter(torch.zeros(2, d))
        nn.init.normal_(self.typ, std=0.02)
        self.blocks = nn.ModuleList([PromptBlock(d, heads) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(d)
        self.max_steps, self.n_heads = max_steps, heads

    def memory(
        self, state: Tensor, own_action: Tensor, opp_action: Tensor, generator: torch.Generator | None = None
    ) -> HybridMemory:
        key_parts, values = super().memory(state, own_action, opp_action, generator)
        n, R, T, _ = state.shape
        episode, step = prompt_steps(R, T, self.max_steps, generator, state.device)
        x = self.p_in(tokens(state, own_action, opp_action)[:, episode, step]) + self.pos[step] + self.typ[0]
        cache = []
        for block in self.blocks:
            q, k, v = block.heads(x)
            cache.append((k, v))
            x = block.finish(x, F.scaled_dot_product_attention(q, k, v))
        return key_parts, values, cache

    def forward(
        self, memory: HybridMemory, state: Tensor, own_action: Tensor, opp_action: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        key_parts, values, cache = memory
        n, E, T, F_ = state.shape
        A = ACTION_DIM
        s, a, o = state.reshape(n * E, T, F_), own_action.reshape(n * E, T, A), opp_action.reshape(n * E, T, A)
        x = tokens(s, a, o)
        windows = past_windows(x, self.window) if self.live_history else self.state_only(x[:, :, None])
        q = self.keys(windows, s[..., self.layout.condition])
        v = values.repeat_interleave(E, 0)
        read, attn = self.xattn(q, [p.repeat_interleave(E, 0) for p in key_parts], v)
        if not self.retrieval:
            read = torch.zeros_like(read)
        extra = self.r_proj(read) + self.c_proj(v.mean(1, keepdim=True))
        h = self.l_in(self.live_tokens(s, a, o)) + self.pos[:T] + self.typ[1] + extra
        h = h.reshape(n, E * T, self.d)
        causal = torch.ones(T, T, dtype=torch.bool, device=state.device).tril()
        h = attend_live(self.blocks, cache, h, torch.block_diag(*[causal] * E))
        out = self.head(self.ln_out(h)).view(n, E, T, 2 * A)
        entropy = -(attn * torch.log(attn + 1e-9)).sum(-1).mean()
        return out[..., :A], out[..., A:].clamp(-4.0, 1.0), entropy

    def player(self, memory: HybridMemory, deterministic: bool = False) -> HybridPlayer:
        return HybridPlayer(self, memory, deterministic)

    def rollout_player(self, memory: HybridMemory, copies: int) -> HybridPlayer:
        key_parts, values, cache = memory
        return HybridPlayer(
            self,
            (
                [p.detach().repeat(copies, 1, 1) for p in key_parts],
                values.detach().repeat(copies, 1, 1),
                [(k.detach(), v.detach()) for k, v in cache],
            ),
        )


class HybridPlayer:
    """Batch row b plays copy b // n of strategy b % n. The memory is repeated per copy, the prompt is shared."""

    def __init__(self, model: HybridReader, memory: HybridMemory, deterministic: bool = False):
        self.model, self.deterministic = model, deterministic
        self.key_parts, self.values, self.cache = memory
        self.n = self.cache[0][0].shape[0]
        self.identity = model.c_proj(self.values.mean(1))

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size % self.n:
            raise ValueError("the batch must hold a whole number of copies of every strategy")
        m = self.model
        self.live = [None] * len(m.blocks)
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
        x = (m.l_in(torch.cat([s, prev_own, self.prev_opp], -1)) + m.pos[self.t] + m.typ[1] + extra)[:, None]
        x = step_live(m.blocks, self.cache, self.live, x, self.n, m.n_heads)
        out = m.head(m.ln_out(x[:, 0]))
        mu, log_std = out[:, :ACTION_DIM], out[:, ACTION_DIM:].clamp(-4.0, 1.0)
        return mu if self.deterministic else mu + torch.exp(log_std) * torch.randn_like(mu)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        own, opp = (action_a, action_b) if self.seat == 0 else (action_b, action_a)
        self.buffer = torch.cat([self.buffer[:, 1:], torch.cat([self.last_state, own, opp], -1)[:, None]], 1)
        self.prev_own, self.prev_opp = own, opp
        self.t += 1
