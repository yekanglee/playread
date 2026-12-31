"""PlayRead for Leduc hold'em.

Every recorded decision becomes a memory token: the q-th own decision of recorded hand j is

    m = Enc_causal( W_x x_s + E_act[a] + E_probe[probe_j] + E_seat[seat_j] + pos_q )   within the hand.

A query is an information state s. Its live hand is the chain of the player's own earlier decision points,
prefix[s], embedded as u_t = W_x x_{prefix[s][t]} + pos_t + W_c c with c the mean memory token, and
passed through blocks of causal self-attention, cross-attention to the memory and an MLP. The head reads
the logits over the legal actions of s at the last position of the chain. Querying all 936 information
states gives the inferred table, which the sequence form scores exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from playread.data.leduc import N_PROBE_TOKEN, Record
from playread.games.leduc import LeducTree, normalise

Memory = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.d, self.h = d, heads
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d // self.h).transpose(1, 2)

    def kv_of(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(y).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, x, k, v, mask=None, causal: bool = False) -> torch.Tensor:
        y = F.scaled_dot_product_attention(self.split(self.q(x)), k, v, attn_mask=mask, is_causal=causal)
        B, _, L, _ = y.shape
        return self.o(y.transpose(1, 2).reshape(B, L, self.d))


class EncoderBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        k, v = self.att.kv_of(h)
        x = x + self.att(h, k, v, causal=True)
        return x + self.mlp(self.ln2(x))


class DecoderBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_att, self.cross = Attention(d, heads), Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor, n: int, Q: int) -> torch.Tensor:
        """x [n * Q, L, d] live hands, mem [n, M, d] memory tokens, mem_mask [n, 1, 1, M]."""
        L, d = x.shape[1], x.shape[2]
        h = self.ln1(x)
        k, v = self.self_att.kv_of(h)
        x = x + self.self_att(h, k, v, causal=True)
        h = self.ln2(x).view(n, Q * L, d)
        k, v = self.cross.kv_of(mem)
        x = x + self.cross(h, k, v, mask=mem_mask).view(n * Q, L, d)
        return x + self.mlp(self.ln3(x))


class LeducPlayRead(nn.Module):
    def __init__(
        self,
        tree: LeducTree,
        d: int = 128,
        heads: int = 4,
        enc_layers: int = 2,
        dec_layers: int = 3,
        n_probe: int = N_PROBE_TOKEN,
    ):
        super().__init__()
        self.d, self.L, self.S, self.A = d, tree.L, tree.S, tree.A
        self.x_enc = nn.Linear(tree.X.shape[1], d)
        self.x_dec = nn.Linear(tree.X.shape[1], d)
        self.e_act = nn.Embedding(tree.A, d)
        self.e_probe = nn.Embedding(n_probe, d)
        self.e_seat = nn.Embedding(2, d)
        self.pos_enc = nn.Parameter(torch.randn(1, tree.L, d) * 0.02)
        self.pos_dec = nn.Parameter(torch.randn(1, tree.L, d) * 0.02)
        self.enc = nn.ModuleList([EncoderBlock(d, heads) for _ in range(enc_layers)])
        self.enc_ln = nn.LayerNorm(d)
        self.c_proj = nn.Linear(d, d)
        self.dec = nn.ModuleList([DecoderBlock(d, heads) for _ in range(dec_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, tree.A)
        # the game's static tensors; not part of the state dict
        self.register_buffer("features", torch.as_tensor(tree.X), persistent=False)
        self.register_buffer("chain", torch.as_tensor(tree.prefix), persistent=False)
        self.register_buffer("chain_last", torch.as_tensor(tree.prefix_len - 1), persistent=False)
        self.register_buffer("legal", torch.as_tensor(tree.mask), persistent=False)

    def memory(self, info, action, mask, probe, seat) -> Memory:
        """info, action, mask [n, H, L] and probe, seat [n, H] -> memory tokens [n, H * L, d], their mask
        and the mean token c."""
        n, H, L = info.shape
        x = (self.x_enc(self.features[info]) + self.e_act(action) + self.e_probe(probe)[:, :, None]
             + self.e_seat(seat)[:, :, None] + self.pos_enc[:, :L])  # fmt: skip
        x = x.reshape(n * H, L, self.d)
        for block in self.enc:
            x = block(x)
        mem = self.enc_ln(x).view(n, H * L, self.d)
        km = mask.reshape(n, H * L)
        c = (mem * km[..., None]).sum(1) / km.sum(1, keepdim=True).clamp(min=1)
        return mem, km, c

    def forward(self, memory: Memory, states: torch.Tensor) -> torch.Tensor:
        """Logits [n, Q, A] at the query information states [n, Q]."""
        mem, km, c = memory
        chains, last = self.chain[states], self.chain_last[states]
        n, Q, L = chains.shape
        x = self.x_dec(self.features[chains]) + self.pos_dec[:, :L] + self.c_proj(c)[:, None, None]
        x = x.reshape(n * Q, L, self.d)
        mem_mask = km[:, None, None, :].bool()
        for block in self.dec:
            x = block(x, mem, mem_mask, n, Q)
        out = self.head(self.ln_f(x)).view(n, Q, L, -1)
        return out.gather(2, last[:, :, None, None].expand(n, Q, 1, out.shape[-1]))[:, :, 0]

    def encode(self, record: Record, rows: Sequence[int], k: int) -> Memory:
        """Memory of the first k hands of the records of `rows`."""
        dev = self.features.device
        return self.memory(
            torch.as_tensor(record["info"][rows, :k], device=dev),
            torch.as_tensor(record["action"][rows, :k], device=dev),
            torch.as_tensor(record["mask"][rows, :k], device=dev).float(),
            torch.as_tensor(record["probe"][rows, :k], device=dev),
            torch.as_tensor(record["seat"][rows, :k], device=dev),
        )

    def all_states(self, n: int) -> torch.Tensor:
        return torch.arange(self.S, device=self.features.device)[None].expand(n, -1)

    def action_probs(self, logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits.float().masked_fill(~legal, -1e30), -1)

    @torch.no_grad()
    def table_from_memory(self, memory: Memory, chunk: int = 8) -> np.ndarray:
        """Inferred tables [n, S, A], the reader queried at every information state."""
        mem, km, c = memory
        n = mem.shape[0]
        out = np.zeros((n, self.S, self.A))
        for a in range(0, n, chunk):
            m = min(n, a + chunk) - a
            logits = self(tuple(t[a : a + m] for t in (mem, km, c)), self.all_states(m))
            out[a : a + m] = self.action_probs(logits, self.legal[None]).double().cpu().numpy()
        return normalise(out, self.legal.cpu().numpy())

    @torch.no_grad()
    def infer_tables(self, record: Record, rows: Sequence[int], k: int, chunk: int = 16) -> np.ndarray:
        """Read the first k hands of each record into a table over all information states."""
        out = np.zeros((len(rows), self.S, self.A))
        for a in range(0, len(rows), chunk):
            rs = rows[a : a + chunk]
            out[a : a + len(rs)] = self.table_from_memory(self.encode(record, rs, k), chunk=len(rs))
        return out
