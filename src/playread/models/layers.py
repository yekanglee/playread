"""Transformer layers shared by the readers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TransformerBlock(nn.Module):
    """Pre-norm self-attention block. With a cache dict, the input holds only new tokens, which attend to
    everything cached so far."""

    def __init__(self, d: int, heads: int = 4, causal: bool = False, mlp_ratio: int = 4):
        super().__init__()
        self.d, self.h, self.causal = d, heads, causal
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))

    def forward(self, x: Tensor, cache: dict | None = None) -> Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, -1)
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v)]
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class CausalTransformer(nn.Module):
    """Causal transformer over the steps of a match, with learned positions."""

    def __init__(self, d_in: int, d: int = 64, layers: int = 2, heads: int = 4, max_len: int = 100):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads, causal=True) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x: Tensor, extra: Tensor | None = None) -> Tensor:
        """x [B, T, d_in], extra (added to every input embedding) broadcastable to [B, T, d] -> [B, T, d]."""
        T = x.shape[1]
        h = self.inp(x) + self.pos[:, :T] + (0 if extra is None else extra)
        for block in self.blocks:
            h = block(h)
        return self.ln(h)

    def step(self, x_t: Tensor, extra_t: Tensor, caches: list[dict], t: int) -> Tensor:
        """One new token at position t with per-layer KV caches. x_t [B, d_in], extra_t [B, d] -> [B, d]."""
        h = self.inp(x_t)[:, None] + self.pos[:, t : t + 1] + extra_t[:, None]
        for block, cache in zip(self.blocks, caches):
            h = block(h, cache)
        return self.ln(h)[:, 0]


class WindowEncoder(nn.Module):
    """Encoder over a short window of tokens, summarized by a CLS token.

    `segments` gives lengths of consecutive parts of the window that each get a learned embedding
    (for example past and future).
    """

    MAX_BATCH = 16384  # CUDA attention kernels reject very large batches of sequences

    def __init__(
        self,
        d_in: int,
        out: int,
        d: int = 64,
        layers: int = 1,
        heads: int = 4,
        max_len: int = 32,
        segments: list[int] | None = None,
    ):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, std=0.02)
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d))
        nn.init.normal_(self.pos, std=0.02)
        self.segments = segments
        if segments:
            self.seg = nn.Parameter(torch.zeros(len(segments), d))
            nn.init.normal_(self.seg, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads, causal=False) for _ in range(layers)])
        self.ln, self.out = nn.LayerNorm(d), nn.Linear(d, out)

    def forward(self, w: Tensor) -> Tensor:
        """w [..., L, d_in] -> [..., out]"""
        lead, L = w.shape[:-2], w.shape[-2]
        flat = w.reshape(-1, L, w.shape[-1])
        chunks = [self._encode(flat[i : i + self.MAX_BATCH]) for i in range(0, flat.shape[0], self.MAX_BATCH)]
        return torch.cat(chunks, 0).reshape(*lead, -1)

    def _encode(self, w: Tensor) -> Tensor:
        L = w.shape[1]
        x = self.inp(w)
        if self.segments:
            x = x + torch.cat([self.seg[i].expand(n, -1) for i, n in enumerate(self.segments)], 0)[None]
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos[:, : L + 1]
        for block in self.blocks:
            h = block(h)
        return self.out(self.ln(h[:, 0]))


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out)
    )


def gaussian_nll(mu: Tensor, log_std: Tensor, action: Tensor) -> Tensor:
    """Mean negative log-likelihood of `action` under a diagonal Gaussian, up to a constant."""
    return (0.5 * (action - mu) ** 2 * torch.exp(-2.0 * log_std) + log_std).mean()
