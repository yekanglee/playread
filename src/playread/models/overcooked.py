"""Readers for Overcooked.

All readers share one interface, so that one training loop and one evaluation serve them all:

    context(feat, own, partner, layout)          a strategy's record -> its context
    logits(context, feat, own, partner, layout)  teacher-forced action logits on episodes of the strategy
    player(context, layout, n_games)             a policy that plays the strategy in n_games games per strategy

Records are feat [n, R, T, N_FEATURES] (raw features), own and partner [n, R, T] (action ids) and layout [n]
(one layout per strategy). A step token is [features / scale, layout one-hot, own action one-hot, partner
action one-hot]; a query of the Markov readers is [features / scale, layout one-hot].

- PlayReadReader: PlayRead with Overcooked tokens and a categorical head. A memory key holds the step before
  the moment and the moment's own observation; the live model is a causal transformer restricted to the last
  `band` steps, with absolute positions over the 400 steps of a game.
- CNPReader, ANPReader, SetEncReader: conditional and attentive neural processes and a pooled set encoder.
  They are Markov in the live game and their widths match PlayRead's parameter count.
- PromptDTReader: Prompt-DT (Xu et al., 2022) without return tokens.
- OutcomeEmbedding: an embedding of a record trained end to end with a pairwise score readout.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.baselines.neural_process import SetBlock
from playread.games.overcooked.env import LAYOUTS, N_ACTIONS, N_FEATURES
from playread.models.context_window import PromptBlock, prompt_steps
from playread.models.layers import TransformerBlock, WindowEncoder
from playread.models.playread import FactorizedCrossAttention, past_windows
from playread.strategies.overcooked import BankPolicy, feature_scale

N_LAYOUTS = len(LAYOUTS)
TOKEN_DIM = N_FEATURES + N_LAYOUTS + 2 * N_ACTIONS
QUERY_DIM = N_FEATURES + N_LAYOUTS
OBS_DIM = TOKEN_DIM - 2 * N_ACTIONS  # the part of a token that is not an action

Memory = tuple[Tensor, Tensor]  # keys [n, M, dk], values [n, M, d]


def step_tokens(feat: Tensor, layout: Tensor, own: Tensor, partner: Tensor, scale: Tensor) -> Tensor:
    """feat [..., T, N_FEATURES], layout [...] (one per episode), own and partner [..., T] (ids, -1 = none)
    -> [..., T, TOKEN_DIM]."""
    lay = F.one_hot(layout.long(), N_LAYOUTS).float()[..., None, :].expand(*feat.shape[:-1], N_LAYOUTS)

    def onehot(a: Tensor) -> Tensor:
        return F.one_hot(a.long().clamp(min=0), N_ACTIONS).float() * (a >= 0).float()[..., None]

    return torch.cat([feat.float() / scale, lay, onehot(own), onehot(partner)], -1)


def query_tokens(feat: Tensor, layout: Tensor, scale: Tensor) -> Tensor:
    """feat [..., N_FEATURES], layout broadcastable to feat.shape[:-1] -> [..., QUERY_DIM]."""
    lay = F.one_hot(layout.long(), N_LAYOUTS).float().expand(*feat.shape[:-1], N_LAYOUTS)
    return torch.cat([feat.float() / scale, lay], -1)


def soft_cross_entropy(logits: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    """Cross-entropy against target distributions, averaged over the positions where mask is set."""
    loss = -(target * torch.log_softmax(logits, -1)).sum(-1)
    return loss.mean() if mask is None else (loss * mask).sum() / mask.sum().clamp(min=1)


# --------------------------------------------------------------------------------------------- PlayRead
def band_mask(T: int, band: int, device: torch.device | str) -> Tensor:
    """[T, T] boolean mask: step t attends to steps t - band + 1 .. t."""
    i = torch.arange(T, device=device)
    return (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - band)


def _masked_block(block: TransformerBlock, x: Tensor, mask: Tensor) -> Tensor:
    B, T, D = x.shape
    q, k, v = block.qkv(block.ln1(x)).split(D, -1)
    q, k, v = [t.view(B, T, block.h, D // block.h).transpose(1, 2) for t in (q, k, v)]
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + block.proj(y.transpose(1, 2).reshape(B, T, D))
    return x + block.mlp(block.ln2(x))


class BandTransformer(nn.Module):
    """Causal transformer whose attention reaches the last `band` steps, with learned absolute positions.

    In play the per-layer caches keep band - 1 steps, which is what the band mask trains.
    """

    def __init__(self, d_in: int, d: int, layers: int, heads: int, max_len: int, band: int):
        super().__init__()
        self.W = band
        self.inp = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads, causal=True) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x: Tensor, extra: Tensor, t0: int = 0) -> Tensor:
        """x [B, T, d_in] for steps t0 .. t0 + T - 1, extra [B, T, d] -> [B, T, d]."""
        T = x.shape[1]
        mask = band_mask(T, self.W, x.device)
        h = self.inp(x) + self.pos[:, t0 : t0 + T] + extra
        for block in self.blocks:
            h = _masked_block(block, h, mask)
        return self.ln(h)

    def step(self, x_t: Tensor, extra_t: Tensor, caches: list[dict], t: int) -> Tensor:
        h = self.inp(x_t)[:, None] + self.pos[:, t : t + 1] + extra_t[:, None]
        for block, cache in zip(self.blocks, caches):
            if "k" in cache and cache["k"].shape[2] >= self.W:
                cache["k"], cache["v"] = cache["k"][:, :, -(self.W - 1) :], cache["v"][:, :, -(self.W - 1) :]
            h = block(h, cache)
        return self.ln(h)[:, 0]


class PlayReadNet(nn.Module):
    """PlayRead for Overcooked.

    Args:
        window: steps before a moment in its key and value (a key also holds the moment's observation).
        lookahead: steps from the moment in its value.
        stride: steps between the moments of the memory.
        band: steps the live model attends to.
    """

    def __init__(
        self,
        window: int = 1,
        lookahead: int = 10,
        stride: int = 5,
        d: int = 128,
        dk: int = 64,
        layers: int = 4,
        heads: int = 4,
        horizon: int = 400,
        band: int = 32,
    ):
        super().__init__()
        self.window, self.lookahead, self.stride, self.d = window, lookahead, stride, d
        self.k_all = WindowEncoder(TOKEN_DIM, dk, d, max_len=window + 1)
        self.val = WindowEncoder(TOKEN_DIM, d, d, max_len=window + lookahead, segments=[window, lookahead])
        self.xattn = FactorizedCrossAttention(1, dk, d, heads)
        self.gpt = BandTransformer(TOKEN_DIM, d, layers, heads, horizon, band)
        self.r_proj, self.c_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.head = nn.Linear(d, N_ACTIONS)
        self.register_buffer("scale", feature_scale())

    @property
    def receptive_field(self) -> int:
        """Steps back the stacked band layers see."""
        return len(self.gpt.blocks) * (self.gpt.W - 1)

    @staticmethod
    def observation(x: Tensor) -> Tensor:
        """A token with its two actions zeroed."""
        return torch.cat([x[..., :OBS_DIM], torch.zeros_like(x[..., OBS_DIM:])], -1)

    def key_windows(self, x: Tensor) -> Tensor:
        """x [B, T, TOKEN_DIM] -> [B, T, window + 1, TOKEN_DIM]: the steps before t and t's observation."""
        return torch.cat([past_windows(x, self.window), self.observation(x)[:, :, None]], 2)

    def memory(self, feat: Tensor, own: Tensor, partner: Tensor, layout: Tensor, stride: int | None = None) -> Memory:
        """A record [n, R, T, .] -> keys [n, M, dk] and values [n, M, d]; layout is [n] or [n, R]."""
        n, R, T = own.shape
        lay = layout[:, None].expand(n, R) if layout.dim() == 1 else layout
        x = step_tokens(feat, lay, own, partner, self.scale).reshape(n * R, T, TOKEN_DIM)
        anchors = torch.arange(self.window, T - self.lookahead + 1, stride or self.stride, device=x.device)
        past = past_windows(x, self.window)
        keys = torch.cat([past, self.observation(x)[:, :, None]], 2)[:, anchors]
        future = x.unfold(1, self.lookahead, 1)[:, anchors].permute(0, 1, 3, 2)
        k, v = self.k_all(keys), self.val(torch.cat([past[:, anchors], future], 2))
        return k.reshape(n, R * len(anchors), -1), v.reshape(n, R * len(anchors), -1)

    def live_tokens(self, feat: Tensor, layout: Tensor, own: Tensor, partner: Tensor) -> Tensor:
        """Inputs of the live model: [features_t, layout, own a_{t-1}, partner a_{t-1}]."""

        def shift(a: Tensor) -> Tensor:
            return torch.cat([torch.full_like(a[..., :1].long(), -1), a[..., :-1].long()], -1)

        return step_tokens(feat, layout, shift(own), shift(partner), self.scale)

    def forward(
        self,
        memory: Memory,
        feat: Tensor,
        own: Tensor,
        partner: Tensor,
        layout: Tensor,
        t0: int = 0,
        C: int | None = None,
    ) -> Tensor:
        """Episodes [n, R, T, .] of n strategies -> logits [n, R, C, N_ACTIONS] for steps t0 .. t0 + C - 1.

        Keys and live inputs come from the whole episode; with the band mask a crop is exact at every step
        that has receptive_field steps before it inside the crop (or when t0 = 0).
        """
        k, v = memory
        n, R, T = own.shape
        C = T - t0 if C is None else C
        lay = layout[:, None].expand(n, R)
        x = step_tokens(feat, lay, own, partner, self.scale).reshape(n * R, T, TOKEN_DIM)
        q = self.k_all(self.key_windows(x)[:, t0 : t0 + C]).reshape(n, R * C, -1)
        read, _ = self.xattn([q], [k], v)
        mean_value = self.c_proj(v.mean(1))[:, None]
        extra = (self.r_proj(read) + mean_value).reshape(n * R, C, -1)
        live = self.live_tokens(feat, lay, own, partner).reshape(n * R, T, TOKEN_DIM)[:, t0 : t0 + C]
        return self.head(self.gpt(live, extra, t0=t0)).view(n, R, C, N_ACTIONS)


class PlayReadPlayer:
    """Plays with PlayRead; rows are grouped [n strategies, G games] (row b plays strategy b // G).

    With a true policy, interactive imitation: at each step the true policy's action is executed instead
    with probability beta, and its distribution is kept as the label in `labels`. Actions are drawn from
    the player's own generator.
    """

    def __init__(
        self,
        net: PlayReadNet,
        memory: Memory,
        layout: Tensor,
        G: int,
        true_policy: BankPolicy | None = None,
        beta: float = 0.0,
        generator: torch.Generator | None = None,
    ):
        self.net, self.k, self.v, self.G = net, memory[0], memory[1], G
        self.n, self.layout = self.k.shape[0], layout
        self.mean_value = net.c_proj(self.v.mean(1))
        self.true_policy, self.beta, self.generator = true_policy, beta, generator

    def reset(self, n: int) -> None:
        assert n == self.n * self.G
        device = self.k.device
        self.caches = [{} for _ in self.net.gpt.blocks]
        self.past = torch.zeros(n, self.net.window, TOKEN_DIM, device=device)
        self.prev_own = torch.full((n,), -1, device=device, dtype=torch.long)
        self.prev_partner = torch.full((n,), -1, device=device, dtype=torch.long)
        self.t = 0
        self.row_layout = self.layout.repeat_interleave(self.G)
        self.labels: list[Tensor] = []
        if self.true_policy is not None:
            self.true_policy.reset(n)

    def logits(self, x: Tensor) -> Tensor:
        net, B = self.net, x.shape[0]
        none = torch.full((B, 1), -1, device=x.device)
        self._obs = step_tokens(x[:, None], self.row_layout, none, none, net.scale)[:, 0]
        key = torch.cat([self.past, net.observation(self._obs)[:, None]], 1)
        q = net.k_all(key).view(self.n, self.G, -1)
        read, _ = net.xattn([q], [self.k], self.v)
        extra = net.r_proj(read).reshape(B, -1) + self.mean_value.repeat_interleave(self.G, 0)
        prev_own, prev_partner = self.prev_own[:, None], self.prev_partner[:, None]
        live = step_tokens(x[:, None], self.row_layout, prev_own, prev_partner, net.scale)[:, 0]
        return net.head(net.gpt.step(live, extra, self.caches, self.t))

    def act(self, x: Tensor, s, seat: int, generator: torch.Generator | None = None) -> Tensor:
        with torch.no_grad():
            a = torch.multinomial(torch.softmax(self.logits(x), -1), 1, generator=self.generator)[:, 0]
            if self.true_policy is not None:
                a = _mix_true_action(self, a, x, s, seat)
        return a

    def observe(self, own_action: Tensor, partner_action: Tensor, s) -> None:
        if self.true_policy is not None:
            self.true_policy.observe(own_action, partner_action, s)
        actions = torch.cat(
            [F.one_hot(own_action, N_ACTIONS).float(), F.one_hot(partner_action, N_ACTIONS).float()], -1
        )
        token = torch.cat([self._obs[:, :OBS_DIM], actions], -1)
        self.past = torch.cat([self.past[:, 1:], token[:, None]], 1)
        self.prev_own, self.prev_partner = own_action, partner_action
        self.t += 1


def _mix_true_action(player, a: Tensor, x: Tensor, s, seat: int) -> Tensor:
    """Interactive imitation: record the true policy's distribution and execute its action w.p. beta."""
    p_true = player.true_policy.probs(x, s, seat)
    player.labels.append(p_true)
    a_true = torch.multinomial(p_true, 1, generator=player.generator)[:, 0]
    use_true = torch.rand(a.shape[0], device=a.device, generator=player.generator) < player.beta
    return torch.where(use_true, a_true, a)


class PlayReadReader(nn.Module):
    """PlayReadNet behind the common reader interface."""

    def __init__(self, d: int = 128, layers: int = 4, band: int = 32):
        super().__init__()
        self.net = PlayReadNet(d=d, dk=d // 2, layers=layers, band=band)

    def context(self, feat: Tensor, own: Tensor, partner: Tensor, layout: Tensor, generator=None) -> Memory:
        return self.net.memory(feat, own, partner, layout)

    def logits(self, context: Memory, feat, own, partner, layout, t0: int = 0, C: int | None = None) -> Tensor:
        return self.net(context, feat, own, partner, layout, t0=t0, C=C)

    def player(
        self, context: Memory, layout: Tensor, G: int, true_policy=None, beta=0.0, generator=None
    ) -> PlayReadPlayer:
        return PlayReadPlayer(self.net, context, layout, G, true_policy=true_policy, beta=beta, generator=generator)


# --------------------------------------------------------------------------------------------- Markov readers
def _mlp(d_in: int, d_hidden: int, d_out: int, depth: int) -> nn.Sequential:
    layers = [nn.Linear(d_in, d_hidden), nn.GELU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(d_hidden, d_hidden), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(d_hidden, d_out))


class MarkovReader(nn.Module):
    """Base of the readers that see only the current observation of the live game.

    Subclasses define encode(points [n, N, TOKEN_DIM]) -> context and decode(context, queries [n, Q, QUERY_DIM]).
    When a record has more than max_points steps, a random subset of them is encoded.
    """

    def __init__(self, max_points: int | None = None):
        super().__init__()
        self.max_points = max_points

    def points(self, feat, own, partner, layout, generator=None) -> Tensor:
        n, k, T = own.shape
        lay = layout[:, None].expand(n, k) if layout.dim() == 1 else layout
        x = step_tokens(feat, lay, own, partner, self.scale).reshape(n, k * T, TOKEN_DIM)
        if self.max_points and k * T > self.max_points:
            x = x[:, torch.randperm(k * T, generator=generator)[: self.max_points].to(x.device)]
        return x

    def context(self, feat, own, partner, layout, generator=None, chunk: int = 32):
        x = self.points(feat, own, partner, layout, generator)
        if torch.is_grad_enabled() or x.shape[0] <= chunk:
            return self.encode(x)
        parts = [self.encode(x[c : c + chunk]) for c in range(0, x.shape[0], chunk)]  # bounded memory without grad
        return torch.cat(parts) if torch.is_tensor(parts[0]) else tuple(torch.cat(z) for z in zip(*parts))

    def logits(self, context, feat, own, partner, layout, t0: int = 0, C: int | None = None) -> Tensor:
        n, R, T = own.shape
        C = T - t0 if C is None else C
        q = query_tokens(feat[:, :, t0 : t0 + C], layout[:, None, None], self.scale).reshape(n, R * C, QUERY_DIM)
        return self.decode(context, q).view(n, R, C, N_ACTIONS)

    def player(self, context, layout: Tensor, G: int, true_policy=None, beta=0.0, generator=None) -> MarkovPlayer:
        return MarkovPlayer(self, context, layout, G, true_policy, beta, generator)


class MarkovPlayer:
    """Plays with a Markov reader; rows grouped [n strategies, G games], interactive imitation as PlayReadPlayer."""

    def __init__(
        self, reader: MarkovReader, context, layout: Tensor, G: int, true_policy=None, beta=0.0, generator=None
    ):
        self.reader, self.context, self.layout, self.G = reader, context, layout, G
        self.true_policy, self.beta, self.generator = true_policy, beta, generator
        self.n = layout.shape[0]

    def reset(self, n: int) -> None:
        assert n == self.n * self.G
        self.labels: list[Tensor] = []
        if self.true_policy is not None:
            self.true_policy.reset(n)

    def act(self, x: Tensor, s, seat: int, generator=None) -> Tensor:
        with torch.no_grad():
            q = query_tokens(x.view(self.n, self.G, -1), self.layout[:, None], self.reader.scale)
            logits = self.reader.decode(self.context, q).reshape(self.n * self.G, -1)
            a = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.generator)[:, 0]
            if self.true_policy is not None:
                a = _mix_true_action(self, a, x, s, seat)
        return a

    def observe(self, own_action: Tensor, partner_action: Tensor, s) -> None:
        if self.true_policy is not None:
            self.true_policy.observe(own_action, partner_action, s)


class CNPReader(MarkovReader):
    """Conditional neural process: the mean of an MLP over the record's steps conditions an MLP policy."""

    def __init__(self, h: int = 448, depth: int = 3):
        super().__init__()
        self.enc = _mlp(TOKEN_DIM, h, h, depth)
        self.dec = _mlp(h + QUERY_DIM, h, N_ACTIONS, depth)
        self.register_buffer("scale", feature_scale())

    def encode(self, x: Tensor) -> Tensor:
        return self.enc(x).mean(1)

    def decode(self, r: Tensor, q: Tensor) -> Tensor:
        z = torch.cat([r[:, None].expand(-1, q.shape[1], -1), q.reshape(r.shape[0], -1, QUERY_DIM)], -1)
        return self.dec(z).view(*q.shape[:-1], N_ACTIONS)


class ANPReader(MarkovReader):
    """Attentive neural process (Kim et al., 2019), deterministic path: self-attention over the record's
    steps, cross-attention from the current observation, MLP decoder."""

    def __init__(self, d: int = 224, layers: int = 2, heads: int = 8, dec_depth: int = 2, max_points: int = 1024):
        super().__init__(max_points)
        # head widths that are multiples of 8 keep the memory-efficient attention kernel
        assert (d // heads) % 8 == 0, "head width must be a multiple of 8"
        self.h = heads
        self.inp = nn.Sequential(nn.Linear(TOKEN_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.sa = nn.ModuleList([SetBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.x_enc = nn.Sequential(nn.Linear(QUERY_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.dec = _mlp(d + QUERY_DIM, d, N_ACTIONS, dec_depth)
        self.register_buffer("scale", feature_scale())

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        n, N, _ = x.shape
        r = self.inp(x)
        for block in self.sa:
            r = block(r)
        r = self.ln(r)
        dh = r.shape[-1] // self.h
        K = self.k(self.x_enc(x[..., :QUERY_DIM])).view(n, N, self.h, dh).transpose(1, 2)
        V = self.v(r).view(n, N, self.h, dh).transpose(1, 2)
        return K, V

    def decode(self, context: tuple[Tensor, Tensor], q: Tensor) -> Tensor:
        K, V = context
        n, shape = K.shape[0], q.shape
        q = q.reshape(n, -1, QUERY_DIM)
        Q = self.q(self.x_enc(q)).view(n, q.shape[1], self.h, K.shape[-1]).transpose(1, 2)
        r = F.scaled_dot_product_attention(Q, K, V).transpose(1, 2).reshape(n, q.shape[1], -1)
        return self.dec(torch.cat([self.o(r), q], -1)).view(*shape[:-1], N_ACTIONS)


class SetEncReader(MarkovReader):
    """Pooled in-context embedding (TAO / OMIS style): self-attention over the record's steps, mean-pooled
    to one vector that conditions an MLP policy."""

    def __init__(self, d: int = 256, layers: int = 2, heads: int = 8, out: int = 128, max_points: int = 1024):
        super().__init__(max_points)
        assert (d // heads) % 8 == 0, "head width must be a multiple of 8"
        self.inp = nn.Sequential(nn.Linear(TOKEN_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.sa = nn.ModuleList([SetBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out)
        self.dec = _mlp(out + QUERY_DIM, d, N_ACTIONS, 2)
        self.register_buffer("scale", feature_scale())

    def encode(self, x: Tensor) -> Tensor:
        r = self.inp(x)
        for block in self.sa:
            r = block(r)
        return self.proj(self.ln(r).mean(1))

    def decode(self, z: Tensor, q: Tensor) -> Tensor:
        n, shape = z.shape[0], q.shape
        q = q.reshape(n, -1, QUERY_DIM)
        return self.dec(torch.cat([z[:, None].expand(-1, q.shape[1], -1), q], -1)).view(*shape[:-1], N_ACTIONS)


# --------------------------------------------------------------------------------------------- Prompt-DT
class PromptDTReader(nn.Module):
    """Prompt-DT (Xu et al., 2022) for Overcooked, without return tokens (its Prompt-MT-BC variant).

    Tokens are (state, action) per step with a learned step embedding. The prompt holds contiguous
    segments of the recorded games, at most `max_steps` steps in all, embedded with its own layers and
    attended causally. A live token attends to the prompt and to the tokens of the last K steps, and the
    action at step t is read from the state token of step t.
    """

    def __init__(
        self, d: int = 128, layers: int = 6, heads: int = 4, horizon: int = 400, max_steps: int = 1024, K: int = 20
    ):
        super().__init__()
        self.d, self.h, self.max_steps, self.K = d, heads, max_steps, K
        self.p_s, self.p_a = nn.Linear(QUERY_DIM, d), nn.Embedding(N_ACTIONS + 1, d)  # prompt embeddings
        self.l_s, self.l_a = nn.Linear(QUERY_DIM, d), nn.Embedding(N_ACTIONS + 1, d)  # live embeddings
        self.pos = nn.Parameter(torch.zeros(horizon, d))
        nn.init.normal_(self.pos, std=0.02)
        self.typ = nn.Parameter(torch.zeros(2, d))
        nn.init.normal_(self.typ, std=0.02)
        self.ln_in = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([PromptBlock(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, N_ACTIONS)
        self.register_buffer("scale", feature_scale())

    def embed(
        self, state_emb: nn.Module, action_emb: nn.Module, s: Tensor, a: Tensor, step: Tensor, typ: int
    ) -> Tensor:
        """s [..., L, QUERY_DIM], a [..., L] (-1 = none), step [..., L] -> [..., 2L, d], (state, action) per step."""
        pe = self.pos[step] + self.typ[typ]
        x = torch.stack([state_emb(s) + pe, action_emb(a.long() + 1) + pe], -2)
        return self.ln_in(x.flatten(-3, -2))

    def context(self, feat, own, partner, layout, generator=None) -> list[tuple[Tensor, Tensor]]:
        """A record [n, k, T, .] -> per-layer prompt keys and values [n, h, 2P, d / h]."""
        n, k, T = own.shape
        episode, step = prompt_steps(k, T, self.max_steps, generator, feat.device)
        lay = layout[:, None].expand(n, k) if layout.dim() == 1 else layout
        s = query_tokens(feat, lay[:, :, None], self.scale)[:, episode, step]
        x = self.embed(self.p_s, self.p_a, s, own[:, episode, step], step.expand(n, -1), 0)
        cache = []
        for block in self.blocks:
            q, k_, v = block.heads(x)
            cache.append((k_, v))
            x = block.finish(x, F.scaled_dot_product_attention(q, k_, v, is_causal=True))
        return cache

    def logits(self, context, feat, own, partner, layout, t0: int = 0, C: int | None = None) -> Tensor:
        """Episodes [n, R, T, .] -> logits [n, R, C, N_ACTIONS] for steps t0 .. t0 + C - 1."""
        n, R, T = own.shape
        C = T - t0 if C is None else C
        device = feat.device
        s = query_tokens(feat[:, :, t0 : t0 + C], layout[:, None, None], self.scale)
        step = torch.arange(t0, t0 + C, device=device).expand(n, R, -1)
        x = self.embed(self.l_s, self.l_a, s, own[:, :, t0 : t0 + C], step, 1).reshape(n * R, 2 * C, self.d)
        P = context[0][0].shape[2]
        i = torch.arange(2 * C, device=device)
        token_step = i // 2
        live = (i[None, :] <= i[:, None]) & (token_step[None, :] >= token_step[:, None] - self.K + 1)
        mask = torch.cat([torch.ones(2 * C, P, dtype=torch.bool, device=device), live], 1)
        for block, (kp, vp) in zip(self.blocks, context):
            q, k_, v = block.heads(x)
            kp_, vp_ = kp.repeat_interleave(R, 0), vp.repeat_interleave(R, 0)
            y = F.scaled_dot_product_attention(q, torch.cat([kp_, k_], 2), torch.cat([vp_, v], 2), attn_mask=mask)
            x = block.finish(x, y)
        return self.head(self.ln(x).view(n, R, C, 2, self.d)[:, :, :, 0])

    def player(self, context, layout: Tensor, G: int, true_policy=None, beta=0.0, generator=None) -> PromptDTPlayer:
        return PromptDTPlayer(self, context, layout, G, true_policy, beta, generator)


class PromptDTPlayer:
    """Plays with Prompt-DT; rows grouped [n strategies, G games]. The games of a strategy share its prompt,
    and each row keeps the tokens of its last K steps."""

    def __init__(
        self, net: PromptDTReader, context, layout: Tensor, G: int, true_policy=None, beta=0.0, generator=None
    ):
        self.net, self.context, self.layout, self.G = net, context, layout, G
        self.true_policy, self.beta, self.generator = true_policy, beta, generator
        self.n = layout.shape[0]

    def reset(self, n: int) -> None:
        assert n == self.n * self.G
        self.cache: list[tuple[Tensor, Tensor] | None] = [None] * len(self.net.blocks)
        self.t = 0
        self.labels: list[Tensor] = []
        self.row_layout = self.layout.repeat_interleave(self.G)
        if self.true_policy is not None:
            self.true_policy.reset(n)

    def _forward(self, x: Tensor, is_state: bool) -> Tensor:
        """One token per row x [B, d] -> hidden [B, d]; its keys and values join the cache.

        As in the teacher-forced mask, a state token of step t sees steps t - K + 1 .. t (2K - 1 tokens with
        itself) and an action token one more, so the cache is trimmed to that many after the token joins.
        """
        net, n, G = self.net, self.n, self.G
        B, x = x.shape[0], x[:, None]
        keep = 2 * net.K - (1 if is_state else 0)
        for i, (block, (kp, vp)) in enumerate(zip(net.blocks, self.context)):
            q, k, v = block.heads(x)
            dh = q.shape[-1]
            c = self.cache[i]
            c = (k, v) if c is None else (torch.cat([c[0], k], 2)[:, :, -keep:], torch.cat([c[1], v], 2)[:, :, -keep:])
            self.cache[i] = c
            Q = q.view(n, G, net.h, dh)  # rows are strategy-major
            score_prompt = torch.einsum("nghd,nhpd->nghp", Q, kp)
            score_live = (q * c[0]).sum(-1)
            w = torch.softmax(torch.cat([score_prompt.reshape(B, net.h, -1), score_live], -1) / math.sqrt(dh), -1)
            P = kp.shape[2]
            y = torch.einsum("nghp,nhpd->nghd", w[:, :, :P].view(n, G, net.h, P), vp).reshape(B, net.h, 1, dh)
            y = y + (w[:, :, P:, None] * c[1]).sum(2)[:, :, None]
            x = block.finish(x, y)
        return x[:, 0]

    def act(self, x: Tensor, s, seat: int, generator=None) -> Tensor:
        with torch.no_grad():
            net = self.net
            token = net.ln_in(net.l_s(query_tokens(x, self.row_layout, net.scale)) + net.pos[self.t] + net.typ[1])
            logits = net.head(net.ln(self._forward(token, True)))
            a = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.generator)[:, 0]
            if self.true_policy is not None:
                a = _mix_true_action(self, a, x, s, seat)
        return a

    def observe(self, own_action: Tensor, partner_action: Tensor, s) -> None:
        with torch.no_grad():
            net = self.net
            if self.true_policy is not None:
                self.true_policy.observe(own_action, partner_action, s)
            token = net.ln_in(net.l_a(own_action.long() + 1) + net.pos[self.t] + net.typ[1])
            self._forward(token, False)
            self.t += 1


# --------------------------------------------------------------------------------------------- embedding
class OutcomeEmbedding(nn.Module):
    """An embedding of a record with a pairwise readout of the team score (Grover et al., 2018 style).

    The encoder is a transformer over every `stride`-th step of a recorded game, mean-pooled over steps and
    projected; a strategy's embedding is the mean over its recorded games. The readout maps [strategy,
    partner, layout one-hot] to the team score / 20.
    """

    def __init__(
        self, d: int = 128, layers: int = 2, heads: int = 4, out: int = 64, horizon: int = 400, stride: int = 4
    ):
        super().__init__()
        self.stride = stride
        self.tok = nn.Linear(TOKEN_DIM, d)
        self.pos = nn.Parameter(torch.zeros(1, horizon // stride, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.proj = nn.Linear(d, out)
        self.ro = nn.Sequential(
            nn.Linear(2 * out + N_LAYOUTS, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1)
        )
        self.register_buffer("scale", feature_scale())

    def embed(self, feat: Tensor, own: Tensor, partner: Tensor, layout: Tensor) -> Tensor:
        """Records [n, k, T, .] -> [n, out]."""
        n, k, _ = own.shape
        sl = slice(None, None, self.stride)
        x = step_tokens(feat[:, :, sl], layout[:, None].expand(n, k), own[:, :, sl], partner[:, :, sl], self.scale)
        h = self.enc(self.tok(x.reshape(n * k, -1, TOKEN_DIM)) + self.pos)
        return self.proj(h.mean(1)).view(n, k, -1).mean(1)

    def readout(self, e_strategy: Tensor, e_partner: Tensor, layout: Tensor) -> Tensor:
        return self.ro(torch.cat([e_strategy, e_partner, F.one_hot(layout.long(), N_LAYOUTS).float()], -1))[..., 0]


READERS = ("playread", "cnp", "anp", "setenc", "promptdt")


def build_reader(method: str) -> nn.Module:
    """A reader at PlayRead's parameter count.

    Parameters: playread 1,390,790; cnp 1,404,534; anp 1,339,526; setenc 1,391,942; promptdt 1.25M (as
    published). Attention head widths are multiples of 8 (anp 7 x 32, setenc 11 x 24).
    """
    if method == "playread":
        return PlayReadReader()
    if method == "cnp":
        return CNPReader(h=464, depth=3)
    if method == "anp":
        return ANPReader(d=224, heads=7, dec_depth=3)
    if method == "setenc":
        return SetEncReader(d=264, heads=11, out=128)
    if method == "promptdt":
        return PromptDTReader(d=128, layers=6, heads=4, max_steps=1024, K=20)
    raise ValueError(f"unknown reader {method!r}")
