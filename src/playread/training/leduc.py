"""Training the Leduc reader on a population, and tuning its memory on a record at test time."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from playread.data.leduc import Record
from playread.games.leduc import LeducTree
from playread.models.leduc import LeducPlayRead, Memory


def _lr_factor(progress: float) -> float:
    """Linear warm-up over the first 5% of training, then a cosine decay."""
    if progress < 0.05:
        return progress / 0.05
    return 0.5 * (1 + math.cos(math.pi * (progress - 0.05) / 0.95))


def train_reader(
    model: LeducPlayRead,
    tree: LeducTree,
    records: Sequence[Record],
    rows: Sequence[int],
    targets: Mapping[int, np.ndarray],
    tables: np.ndarray,
    budgets: Sequence[int],
    *,
    steps: int = 30000,
    batch: int = 32,
    n_query: int = 96,
    on_frac: float = 0.5,
    lr: float = 6e-4,
    dagger_from: float = 0.6,
    dagger_every: int = 2,
    pool: np.ndarray | None = None,
    row_p: np.ndarray | None = None,
    seed: int = 0,
    time_limit: float | None = None,
    device="cpu",
    log: Callable[[str], None] = print,
    log_every: int = 200,
) -> list[tuple[int, float]]:
    """Imitation over the population. Returns the logged (step, mean cross-entropy) pairs.

    Each step reads the first k hands (k drawn from `budgets`) of the records of a batch of rows, from one
    record regime drawn from `records`. The targets are the strategies' own action distributions at query
    information states: half from the states their own hands against pool opponents reach (`targets`,
    hands the record does not contain), half uniform over the tree. From `dagger_from` of the schedule on,
    every `dagger_every`-th step draws the on-policy half from the states the reader's own inferred table
    reaches against a pool opponent instead. `row_p` draws the batch rows from that distribution instead
    of uniformly.
    """
    model.to(device).train()
    records = list(records)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    g = torch.Generator().manual_seed(seed)
    legal = model.legal
    Y = torch.as_tensor(tables, dtype=torch.float32, device=device)
    rows = np.asarray(rows)
    if row_p is not None:
        row_p = torch.as_tensor(np.asarray(row_p, dtype=np.float64))
        assert len(row_p) == len(rows) and abs(float(row_p.sum()) - 1) < 1e-9 and bool((row_p >= 0).all())
    n_on = int(n_query * on_frac)
    t0, total, nb, n_dagger, hist = time.time(), 0.0, 0, 0, []

    for it in range(steps):
        progress = it / steps if time_limit is None else max(it / steps, (time.time() - t0) / time_limit)
        if progress >= 1.0:
            log(f"  time budget reached at step {it}")
            break
        for group in opt.param_groups:
            group["lr"] = lr * max(_lr_factor(progress), 0.02)
        k = int(budgets[int(torch.randint(len(budgets), (1,), generator=g))])
        rec = records[int(torch.randint(len(records), (1,), generator=g))]
        if row_p is None:
            sel = rows[torch.randint(len(rows), (batch,), generator=g).numpy()]
        else:
            sel = rows[torch.multinomial(row_p, batch, replacement=True, generator=g).numpy()]
        if progress >= dagger_from and pool is not None and it % max(1, dagger_every) == 0:
            n_dagger += 1
            with torch.no_grad():
                logits = model(model.encode(rec, sel, k), model.all_states(batch))
                clone = model.action_probs(logits, legal[None]).double().cpu().numpy()
            opp = pool[np.random.default_rng([seed, it]).integers(len(pool), size=1)][0]
            w = np.clip(tree.state_reach(clone, opp), 1e-12, None)
            w /= w.sum(1, keepdims=True)
            on = np.stack([np.random.default_rng([seed, it, i]).choice(tree.S, n_on, p=w[i]) for i in range(batch)])
        else:
            on = np.stack([targets[i][np.random.default_rng([seed, it, int(i)]).integers(len(targets[i]), size=n_on)]
                           for i in sel])  # fmt: skip
        uniform = torch.randint(tree.S, (batch, n_query - n_on), generator=g).numpy()
        q = torch.as_tensor(np.concatenate([on, uniform], 1), device=device)
        logits = model(model.encode(rec, sel, k), q)
        lp = torch.log_softmax(logits.float().masked_fill(~legal[q], -1e30), -1)
        target = Y[torch.as_tensor(sel, device=device)[:, None], q]
        loss = -(target * lp.masked_fill(~legal[q], 0.0)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss)
        nb += 1
        if (it + 1) % log_every == 0 or it == steps - 1:
            rate = opt.param_groups[0]["lr"]
            log(f"  step {it + 1:5d}/{steps}  k {k:3d}  cross-entropy {total / nb:.4f}  lr {rate:.2e}"
                f"  DAgger steps {n_dagger}  {time.time() - t0:.0f}s")  # fmt: skip
            hist.append((it + 1, total / nb))
            total, nb = 0.0, 0
    model.eval()
    return hist


def tune_memory(
    model: LeducPlayRead, record: Record, rows: Sequence[int], k: int, steps: int, lr: float, seed: int = 7
) -> Memory:
    """Memory of the first k hands, with the memory tokens tuned by Adam so that the reader predicts the
    recorded actions of one hand hidden from the memory (a new hand every step). Weights stay fixed."""
    dev = model.features.device
    info, action, mask = (torch.as_tensor(record[key][rows, :k], device=dev) for key in ("info", "action", "mask"))
    with torch.no_grad():
        mem, km, c = model.encode(record, rows, k)
    if steps <= 0 or k < 2:
        return mem, km, c
    n, H, L = info.shape
    legal = model.legal[info]

    def summary(v, keep):
        return (v * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp(min=1)

    v = mem.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    g = torch.Generator().manual_seed(seed)
    with torch.enable_grad():
        for _ in range(steps):
            h = int(torch.randint(H, (1,), generator=g))
            keep = km.clone()
            keep[:, h * L : (h + 1) * L] = 0.0
            logits = model((v, keep, summary(v, keep)), info[:, h]).masked_fill(~legal[:, h], -1e30)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), action[:, h].reshape(-1), reduction="none")
            loss = (ce.view(n, L) * mask[:, h].float()).sum() / mask[:, h].float().sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    v = v.detach()
    return v, km, summary(v, km)


def tuned_tables(
    model: LeducPlayRead, record: Record, rows: Sequence[int], k: int, steps: int, lr: float, seed: int = 7,
    chunk: int = 16,
) -> np.ndarray:  # fmt: skip
    """Inferred tables after memory tuning, in chunks of rows; steps 0 is the plain read."""
    return np.concatenate([
        model.table_from_memory(tune_memory(model, record, rows[a : a + chunk], k, steps, lr, seed), chunk=8)
        for a in range(0, len(rows), chunk)
    ])  # fmt: skip
