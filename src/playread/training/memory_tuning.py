"""Memory tuning: adapt a reader to one strategy at test time without touching its weights.

The memory values built from a strategy's record are tuned on the record itself: at each step one
recorded episode is hidden from the memory and the reader must predict the strategy's actions in it,
the training objective applied to the record. Keys, which index moments, and all weights stay fixed. No
outcome and no ground truth is used.

`block > 0` hides `block` consecutive steps of one episode instead of a whole episode: moments whose
windows overlap those steps leave the memory and the loss covers those steps only, so a record of a
single episode can be tuned as well.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from playread.data.hill import Record
from playread.models.context_window import ContextWindowReader, PromptCache, prompt_steps
from playread.models.layers import gaussian_nll
from playread.models.playread import Memory, PlayRead


def tune_memory(
    model: PlayRead,
    record: Record,
    steps: int,
    lr: float,
    device: torch.device | str,
    *,
    seed: int = 0,
    chunk: int = 100,
    tune_keys: bool = False,
    block: int = 0,
    trust_region: float = 0.0,
) -> tuple[list[Tensor], Tensor, float]:
    """Tune the memory of every strategy of `record` (state/action/opp_action [n, R, T, ...]).

    Returns key parts, tuned values and seconds spent. `steps=0` returns the untuned memory.
    `trust_region > 0` keeps every tuned vector within that relative distance of its initial value.
    """
    S, Am, Ao = (record[k].to(device) for k in ("state", "action", "opp_action"))
    n, R, T = S.shape[:3]
    with torch.no_grad():
        key_parts, v0 = model.memory(S, Am, Ao)
    if steps <= 0 or (R < 2 and block <= 0):
        return key_parts, v0, 0.0
    per_episode = v0.shape[1] // R
    episode_of = torch.arange(R, device=device).repeat_interleave(per_episode)
    anchor_of = torch.arange(0, T - model.lookahead + 1, model.stride, device=device).repeat(R)
    v = v0.clone().requires_grad_(True)
    k0 = key_parts
    if tune_keys:
        key_parts = [p.clone().requires_grad_(True) for p in key_parts]

    def project(x: Tensor, x0: Tensor) -> None:
        d = x - x0
        limit = trust_region * x0.norm(dim=-1, keepdim=True)
        x.copy_(x0 + d * (limit / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(max=1.0))

    opt = torch.optim.Adam([v] + (list(key_parts) if tune_keys else []), lr=lr)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    with torch.enable_grad():
        for _ in range(steps):
            e = int(torch.randint(R, (1,), generator=g))
            if block > 0:
                b0 = int(torch.randint(0, T - block + 1, (1,), generator=g))
                b1 = b0 + block
                hidden = (
                    (episode_of == e) & (anchor_of >= b0 - model.lookahead + 1) & (anchor_of <= b1 - 1 + model.window)
                )
            else:
                b0, b1 = 0, T
                hidden = episode_of == e
            keep = (~hidden).nonzero(as_tuple=True)[0]
            opt.zero_grad()
            for c0 in range(0, n, chunk):
                rows = slice(c0, c0 + chunk)
                memory: Memory = ([p[rows][:, keep] for p in key_parts], v[rows][:, keep])
                mu, log_std, _ = model(memory, S[rows, e : e + 1], Am[rows, e : e + 1], Ao[rows, e : e + 1])
                loss = gaussian_nll(mu[..., b0:b1, :], log_std[..., b0:b1, :], Am[rows, e : e + 1, b0:b1])
                (loss * (min(n, c0 + chunk) - c0) / n).backward()  # mean over all n strategies
            opt.step()
            if trust_region > 0:
                with torch.no_grad():
                    project(v, v0)
                    if tune_keys:
                        for p, p0 in zip(key_parts, k0):
                            project(p, p0)
    return [p.detach() for p in key_parts], v.detach(), time.time() - t0


def context_window_prompt(
    model: ContextWindowReader, record: Record, device: torch.device | str, seed: int, chunk: int = 50
) -> PromptCache:
    """Prompts of every strategy of `record`, with prompt segments drawn from `seed`."""
    S, Am, Ao = (record[k] for k in ("state", "action", "opp_action"))
    with torch.no_grad():
        parts = [
            model.memory(
                S[c0 : c0 + chunk].to(device), Am[c0 : c0 + chunk].to(device), Ao[c0 : c0 + chunk].to(device),
                generator=torch.Generator().manual_seed(seed),
            )
            for c0 in range(0, S.shape[0], chunk)
        ]  # fmt: skip
    return [
        (torch.cat([p[layer][0] for p in parts]), torch.cat([p[layer][1] for p in parts]))
        for layer in range(len(model.blocks))
    ]


def tune_context_window(
    model: ContextWindowReader,
    record: Record,
    steps: int,
    lr: float,
    device: torch.device | str,
    prompt_seed: int,
    *,
    seed: int = 0,
    chunk: int = 30,
    tune_keys: bool = False,
    block: int = 0,
) -> tuple[PromptCache, float]:
    """The same tuning for the context-window reader: the prompt values of every layer are tuned with one
    recorded episode (or a block of steps) hidden from the prompt. Returns the prompt and seconds spent."""
    cache = context_window_prompt(model, record, device, prompt_seed)
    S, Am, Ao = (record[k].to(device) for k in ("state", "action", "opp_action"))
    n, R, T = S.shape[:3]
    if steps <= 0 or (R < 2 and block <= 0):
        return cache, 0.0
    episode_of, step_of = prompt_steps(R, T, model.max_steps, torch.Generator().manual_seed(prompt_seed), device)
    values = [v.clone().requires_grad_(True) for _, v in cache]
    keys = [k.clone().requires_grad_(True) for k, _ in cache] if tune_keys else [k for k, _ in cache]
    opt = torch.optim.Adam(values + (keys if tune_keys else []), lr=lr)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    with torch.enable_grad():
        for _ in range(steps):
            e = int(torch.randint(R, (1,), generator=g))
            if block > 0:
                b0 = int(torch.randint(0, T - block + 1, (1,), generator=g))
                b1 = b0 + block
                hidden = (episode_of == e) & (step_of >= b0) & (step_of < b1)
            else:
                b0, b1 = 0, T
                hidden = episode_of == e
            keep = (~hidden).nonzero(as_tuple=True)[0]
            opt.zero_grad()
            for c0 in range(0, n, chunk):
                rows = slice(c0, c0 + chunk)
                sub = [(k[rows][:, :, keep], v[rows][:, :, keep]) for k, v in zip(keys, values)]
                mu, log_std, _ = model(sub, S[rows, e : e + 1], Am[rows, e : e + 1], Ao[rows, e : e + 1])
                loss = gaussian_nll(mu[..., b0:b1, :], log_std[..., b0:b1, :], Am[rows, e : e + 1, b0:b1])
                (loss * (min(n, c0 + chunk) - c0) / n).backward()  # mean over all n strategies
            opt.step()
    return [(k.detach(), v.detach()) for k, v in zip(keys, values)], time.time() - t0
