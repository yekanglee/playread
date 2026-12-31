"""PlayRead for the iterated prisoner's dilemma, where a move is one of two actions.

Record (k matches of T turns) -> one memory entry per recorded turn t:

    m_t = Enc_causal(E_prev[joint move at t-1] + E_act[own move at t] + pos_t)   within its match

so an entry holds what had happened before t and what the strategy did at t, and sees no later turn.
The summary c is the masked mean of the entries. Token of the live match at turn t:

    x_t = E_prev[joint move at t-1] + pos_t + W_c c

Decoder layers of causal self-attention over the live match, cross-attention to the memory and an MLP
end in a sigmoid head for P(defect at t). Every live turn queries the same memory, so training flattens
(target matches x turns) into one query sequence per strategy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

T_MAX = 200
Memory = tuple[Tensor, Tensor, Tensor]  # entries [n, M, d], key mask [n, M], summary [n, d]


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.d, self.h = d, heads
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def split(self, x: Tensor) -> Tensor:
        """[B, L, d] -> [B, h, L, d/h]"""
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d // self.h).transpose(1, 2)

    def kv_of(self, y: Tensor) -> tuple[Tensor, Tensor]:
        k, v = self.kv(y).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, x: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None, causal: bool = False) -> Tensor:
        q = self.split(self.q(x))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        B, _, L, _ = y.shape
        return self.o(y.transpose(1, 2).reshape(B, L, self.d))


class EncoderBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor) -> Tensor:
        h = self.ln1(x)
        k, v = self.att.kv_of(h)
        x = x + self.att(h, k, v, causal=True)
        return x + self.mlp(self.ln2(x))


class DecoderBlock(nn.Module):
    """Causal self-attention, cross-attention to the memory, MLP. Applied step by step by the callers."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_att, self.cross = Attention(d, heads), Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))


class IPDReader(nn.Module):
    def __init__(
        self,
        d: int = 128,
        heads: int = 4,
        enc_layers: int = 2,
        dec_layers: int = 3,
        T: int = T_MAX,
        retrieval: bool = True,
    ):
        super().__init__()
        self.d, self.h, self.T, self.retrieval = d, heads, T, retrieval
        self.e_prev_enc, self.e_act = nn.Embedding(5, d), nn.Embedding(2, d)
        self.e_prev_dec = nn.Embedding(5, d)
        self.pos_enc = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.pos_dec = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.enc = nn.ModuleList([EncoderBlock(d, heads) for _ in range(enc_layers)])
        self.enc_ln = nn.LayerNorm(d)
        self.c_proj = nn.Linear(d, d)
        self.dec = nn.ModuleList([DecoderBlock(d, heads) for _ in range(dec_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    @staticmethod
    def prev_joint(me: Tensor, op: Tensor) -> Tensor:
        """Moves [..., T] -> index of the previous joint move: 0 at t = 0, else 1 + 2 * own + opponent."""
        j = 1 + 2 * me.long() + op.long()
        return torch.cat([torch.zeros_like(j[..., :1]), j[..., :-1]], -1)

    def memory(self, me: Tensor, op: Tensor, mask: Tensor) -> Memory:
        """Record me, op [n, k, T] with valid matches mask [n, k] -> memory."""
        n, k, T = me.shape
        x = self.e_prev_enc(self.prev_joint(me, op)) + self.e_act(me.long()) + self.pos_enc[:, :T]
        x = x.view(n * k, T, self.d)
        for block in self.enc:
            x = block(x)
        mem = self.enc_ln(x).view(n, k * T, self.d)
        km = mask[:, :, None].expand(n, k, T).reshape(n, k * T)
        c = (mem * km[..., None]).sum(1) / km.sum(1, keepdim=True).clamp(min=1)
        return mem, km, c

    def forward(self, memory: Memory, me: Tensor, op: Tensor) -> Tensor:
        """Live matches me, op [n, R, T] -> defect logits [n, R, T], teacher forced."""
        mem, km, c = memory
        n, R, T = me.shape
        x = self.e_prev_dec(self.prev_joint(me, op)) + self.pos_dec[:, :T] + self.c_proj(c)[:, None, None]
        x = x.view(n * R, T, self.d)
        amask = km[:, None, None, :]
        for b in self.dec:
            h = b.ln1(x)
            k, v = b.self_att.kv_of(h)
            x = x + b.self_att(h, k, v, causal=True)
            if self.retrieval:
                h = b.ln2(x).view(n, R * T, self.d)
                k, v = b.cross.kv_of(mem)
                x = x + b.cross(h, k, v, mask=amask).view(n * R, T, self.d)
            x = x + b.mlp(b.ln3(x))
        return self.head(self.ln_f(x)).view(n, R, T)


class IPDReaderPlayer:
    """n read strategies x n_opp matches each (rows strategy-major) as one batched player, one turn at a
    time with a key-value cache. With greedy=True it plays the likelier move."""

    def __init__(self, net: IPDReader, memory: Memory, n_opp: int, greedy: bool = False):
        self.net, self.n_opp, self.greedy = net, n_opp, greedy
        mem, km, c = memory
        self.n = mem.shape[0]
        self.cross_kv = [b.cross.kv_of(mem) for b in net.dec]
        self.amask = km[:, None, None, :]
        self.cvec = net.c_proj(c)

    def reset(self, n: int, device: torch.device | str) -> None:
        assert n == self.n * self.n_opp
        self.cache: list[tuple[Tensor, Tensor] | None] = [None] * len(self.net.dec)

    def select(self, idx: Tensor) -> None:
        """Keep or duplicate matches, for enumeration trees. Only with a single read strategy."""
        assert self.n == 1
        self.cache = [(k[idx], v[idx]) for k, v in self.cache]
        self.n_opp = len(idx)

    @torch.no_grad()
    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        net, d = self.net, self.net.d
        B = me.shape[0]
        if t == 0:
            j = torch.zeros(B, dtype=torch.long, device=me.device)
        else:
            j = (1 + 2 * me[:, t - 1] + op[:, t - 1]).long()
        x = (net.e_prev_dec(j) + net.pos_dec[0, t] + self.cvec.repeat_interleave(self.n_opp, 0))[:, None]
        for i, b in enumerate(net.dec):
            h = b.ln1(x)
            k, v = b.self_att.kv_of(h)
            if self.cache[i] is not None:
                k = torch.cat([self.cache[i][0], k], 2)
                v = torch.cat([self.cache[i][1], v], 2)
            self.cache[i] = (k, v)
            x = x + b.self_att(h, k, v)
            if net.retrieval:
                h = b.ln2(x).view(self.n, self.n_opp, d)
                K, V = self.cross_kv[i]
                x = x + b.cross(h, K, V, mask=self.amask).view(B, 1, d)
            x = x + b.mlp(b.ln3(x))
        p = torch.sigmoid(net.head(net.ln_f(x))[:, 0, 0])
        return (p > 0.5).float() if self.greedy else p

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        pass
