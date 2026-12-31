"""Context-window reader: the record is placed in the context of one transformer, ahead of the live match.

The prompt holds the recorded steps [s_t, a_t, a_t^opp] in episode and time order. When the record is
longer than `max_steps`, every episode contributes one contiguous segment of max_steps // R steps at a
random offset. Prompt tokens attend to each other in both directions and never see the live match. Live
tokens [s_t, a_{t-1}, a_{t-1}^opp] attend to the whole prompt and causally to the match so far, in the
same layers. Every token gets a learned embedding of its step within its episode and of its type.

The reader is trained by `training.imitation.train_imitation` exactly as PlayRead; only the way the
record reaches the policy differs.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.games.hill import ACTION_DIM, STATE_FEATURES
from playread.models.playread import tokens

PromptCache = list[tuple[Tensor, Tensor]]  # per layer: keys and values [n, h, P, d / h]


class PromptBlock(nn.Module):
    """Pre-norm transformer block whose attention is computed by the caller, so that queries can attend to
    keys from the prompt and from the live match."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.d, self.h = d, heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def heads(self, x: Tensor) -> list[Tensor]:
        """x [B, N, d] -> queries, keys and values [B, h, N, d / h]."""
        B, N, _ = x.shape
        return [t.view(B, N, self.h, self.d // self.h).transpose(1, 2) for t in self.qkv(self.ln1(x)).split(self.d, -1)]

    def finish(self, x: Tensor, y: Tensor) -> Tensor:
        """Residual update of x with the attention output y [B, h, N, d / h]."""
        B, _, N, _ = y.shape
        x = x + self.proj(y.transpose(1, 2).reshape(B, N, self.d))
        return x + self.mlp(self.ln2(x))


def prompt_steps(
    n_episodes: int,
    horizon: int,
    max_steps: int,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Episode and step index of every recorded step that enters a prompt of at most `max_steps` steps."""
    if n_episodes * horizon <= max_steps:
        episode = torch.arange(n_episodes).repeat_interleave(horizon)
        step = torch.arange(horizon).repeat(n_episodes)
    else:
        length = max_steps // n_episodes
        offset = torch.randint(0, horizon - length + 1, (n_episodes,), generator=generator)
        episode = torch.arange(n_episodes).repeat_interleave(length)
        step = (offset[:, None] + torch.arange(length)[None]).reshape(-1)
    return episode.to(device), step.to(device)


def attend_live(blocks: nn.ModuleList, cache: PromptCache, x: Tensor, live_mask: Tensor) -> Tensor:
    """Run live tokens x [n, N, d] through the blocks: each attends to the whole prompt and to the live
    tokens allowed by live_mask [N, N]."""
    n_prompt = cache[0][0].shape[2]
    mask = torch.cat([torch.ones(x.shape[1], n_prompt, dtype=torch.bool, device=x.device), live_mask], 1)
    for block, (kp, vp) in zip(blocks, cache):
        q, k, v = block.heads(x)
        y = F.scaled_dot_product_attention(q, torch.cat([kp, k], 2), torch.cat([vp, v], 2), attn_mask=mask)
        x = block.finish(x, y)
    return x


def _by_strategy(z: Tensor, copies: int, n: int, heads: int) -> Tensor:
    """[copies * n, h, L, dh] -> [n, h, copies, L, dh]"""
    return z.reshape(copies, n, heads, -1, z.shape[-1]).permute(1, 2, 0, 3, 4)


def step_live(
    blocks: nn.ModuleList, cache: PromptCache, live: list, x: Tensor, n: int, heads: int, keep_history: bool = True
) -> Tensor:
    """One live step for a batch of copies: x [B, 1, d] with row b = copy b // n of strategy b % n.

    The prompt keys and values [n, h, P, dh] are shared by the copies of a strategy; `live` holds each
    layer's cache of live keys and values and is updated in place.
    """
    copies = x.shape[0] // n
    for i, (block, (kp, vp)) in enumerate(zip(blocks, cache)):
        q, k, v = block.heads(x)
        dh = q.shape[-1]
        if live[i] is not None and keep_history:
            k, v = torch.cat([live[i][0], k], 2), torch.cat([live[i][1], v], 2)
        live[i] = (k, v)

        Q, Kl, Vl = (_by_strategy(z, copies, n, heads) for z in (q, k, v))
        Q = Q[:, :, :, 0]
        score_prompt = Q @ kp.transpose(-1, -2)
        score_live = (Q[..., None, :] * Kl).sum(-1)
        w = torch.softmax(torch.cat([score_prompt, score_live], -1) / math.sqrt(dh), -1)
        P = kp.shape[2]
        y = w[..., :P] @ vp + (w[..., P:, None] * Vl).sum(-2)
        x = block.finish(x, y.permute(2, 0, 1, 3).reshape(copies * n, heads, 1, dh))
    return x


class ContextWindowReader(nn.Module):
    """Args:
    d, layers, heads: transformer size.
    max_len: longest episode the step embedding covers.
    max_steps: longest prompt, in recorded steps.
    own_actions: let live tokens see the strategy's own past actions.
    live_history: let live tokens attend to the match so far (otherwise only to the prompt and themselves).
    state_dim: size of a state.
    """

    def __init__(
        self,
        d: int = 128,
        layers: int = 6,
        heads: int = 4,
        max_len: int = 100,
        max_steps: int = 1024,
        own_actions: bool = True,
        live_history: bool = True,
        state_dim: int = len(STATE_FEATURES),
    ):
        super().__init__()
        self.d, self.h, self.max_steps = d, heads, max_steps
        self.own_actions, self.live_history = own_actions, live_history
        token_dim = state_dim + 2 * ACTION_DIM
        self.p_in, self.l_in = nn.Linear(token_dim, d), nn.Linear(token_dim, d)
        self.pos = nn.Parameter(torch.zeros(max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.typ = nn.Parameter(torch.zeros(2, d))
        nn.init.normal_(self.typ, std=0.02)
        self.blocks = nn.ModuleList([PromptBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * ACTION_DIM)
        with torch.no_grad():
            self.head.bias[ACTION_DIM:].fill_(-1.6)

    def memory(
        self, state: Tensor, own_action: Tensor, opp_action: Tensor, generator: torch.Generator | None = None
    ) -> PromptCache:
        """Records state [n, R, T, F] -> per-layer prompt keys and values."""
        n, R, T, _ = state.shape
        episode, step = prompt_steps(R, T, self.max_steps, generator, state.device)
        x = self.p_in(tokens(state, own_action, opp_action)[:, episode, step]) + self.pos[step] + self.typ[0]
        cache = []
        for block in self.blocks:
            q, k, v = block.heads(x)
            cache.append((k, v))
            x = block.finish(x, F.scaled_dot_product_attention(q, k, v))
        return cache

    def live_tokens(self, state: Tensor, own_action: Tensor, opp_action: Tensor) -> Tensor:
        z = torch.zeros_like(own_action[..., :1, :])
        own = torch.cat([z, own_action[..., :-1, :]], -2) if self.own_actions else torch.zeros_like(own_action)
        return torch.cat([state, own, torch.cat([z, opp_action[..., :-1, :]], -2)], -1)

    def forward(
        self, cache: PromptCache, state: Tensor, own_action: Tensor, opp_action: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Prompts of n strategies, live episodes state [n, E, T, F] -> mean and log std [n, E, T, 2], 0."""
        n, E, T, _ = state.shape
        x = self.l_in(self.live_tokens(state, own_action, opp_action)) + self.pos[:T] + self.typ[1]
        x = x.reshape(n, E * T, self.d)
        within = torch.ones(T, T, dtype=torch.bool, device=state.device)
        within = within.tril() if self.live_history else torch.eye(T, dtype=torch.bool, device=state.device)
        x = attend_live(self.blocks, cache, x, torch.block_diag(*[within] * E))
        out = self.head(self.ln(x)).view(n, E, T, 2 * ACTION_DIM)
        return out[..., :ACTION_DIM], out[..., ACTION_DIM:].clamp(-4.0, 1.0), torch.zeros((), device=state.device)

    def player(self, cache: PromptCache, deterministic: bool = False) -> ContextWindowPlayer:
        return ContextWindowPlayer(self, cache, deterministic)

    def rollout_player(self, cache: PromptCache, copies: int) -> ContextWindowPlayer:
        return ContextWindowPlayer(self, [(k.detach(), v.detach()) for k, v in cache])


class ContextWindowPlayer:
    """Batch row b plays copy b // n of strategy b % n; each copy keeps its own live cache."""

    def __init__(self, model: ContextWindowReader, cache: PromptCache, deterministic: bool = False):
        self.model, self.cache, self.deterministic = model, cache, deterministic
        self.n = cache[0][0].shape[0]

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size % self.n:
            raise ValueError("the batch must hold a whole number of copies of every strategy")
        self.live = [None] * len(self.model.blocks)
        self.prev_own = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.prev_opp = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.t = 0
        self.seat = None

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        m = self.model
        self.seat = seat
        prev_own = self.prev_own if m.own_actions else torch.zeros_like(self.prev_own)
        x = (m.l_in(torch.cat([s, prev_own, self.prev_opp], -1)) + m.pos[self.t] + m.typ[1])[:, None]
        x = step_live(m.blocks, self.cache, self.live, x, self.n, m.h, keep_history=m.live_history)
        out = m.head(m.ln(x[:, 0]))
        mu, log_std = out[:, :ACTION_DIM], out[:, ACTION_DIM:].clamp(-4.0, 1.0)
        return mu if self.deterministic else mu + torch.exp(log_std) * torch.randn_like(mu)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        self.prev_own, self.prev_opp = (action_a, action_b) if self.seat == 0 else (action_b, action_a)
        self.t += 1
