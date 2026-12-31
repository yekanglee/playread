"""Training a reader by imitation across a population.

Each batch holds training strategies. A random subset of each strategy's probe episodes is its record,
and the reader is trained to give high likelihood to the strategy's actions in other episodes, against
other opponents under other conditions. With interactive imitation (DAgger, Ross et al. 2011) the
batch also plays matches driven by a per-step mixture of the reader and the true strategy, labelled
with the true strategy's action in every state reached. The share of the true strategy falls linearly
from 1 to 0 over the first part of training.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from playread.data.hill import Record
from playread.models.layers import gaussian_nll
from playread.training.interactive import InteractiveImitation, mixture_rollout

logger = logging.getLogger(__name__)


@dataclass
class TargetPairing:
    """Draw each row's targets only among episodes that share a condition (and, if given, an opponent)
    with the row's record episodes. The interactive-imitation matches are then played under a condition
    of the record.

    The default draws are still made, so batch order, record sizes and opponents match the default run.
    """

    record_condition: Tensor  # [n, R]
    target_condition: Tensor  # [n, Rt]
    n_default_targets: int
    seed: int
    record_opponent: Tensor | None = None
    target_opponent: Tensor | None = None


def _paired_targets(pairing: TargetPairing, sel: Tensor, ctx: Tensor, n_targets: int, generator: torch.Generator):
    """Per-row target indices [B, n_targets] among the eligible targets, in random order, repeating when
    fewer are eligible. Also returns the number eligible per row."""
    ok = (pairing.target_condition[sel][:, :, None] == pairing.record_condition[sel][:, ctx][:, None, :]).any(-1)
    if pairing.target_opponent is not None:
        ok &= (pairing.target_opponent[sel][:, :, None] == pairing.record_opponent[sel][:, ctx][:, None, :]).any(-1)
    n_ok = ok.sum(1)
    if not bool((n_ok > 0).all()):
        raise ValueError("a record with no eligible target")
    order = torch.rand(ok.shape, generator=generator).masked_fill(~ok, 2.0).argsort(1)
    return order.gather(1, torch.arange(n_targets)[None, :] % n_ok[:, None]), n_ok


def _pick(record: Record, rows: Tensor, cols: Tensor, device) -> tuple[Tensor, Tensor, Tensor]:
    """Episodes cols ([k] shared by all rows, or [B, k] per row) of the given rows."""
    if cols.dim() == 1:
        return tuple(record[key][rows][:, cols].to(device) for key in ("state", "action", "opp_action"))
    b = torch.arange(len(rows))[:, None]
    return tuple(record[key][rows][b, cols].to(device) for key in ("state", "action", "opp_action"))


def train_imitation(
    model: nn.Module,
    records: Record,
    targets: Record,
    rows: Sequence[int],
    *,
    epochs: int = 300,
    batch_size: int = 32,
    record_sizes: Sequence[int] | None = None,
    n_record: int = 12,
    n_targets: int = 6,
    lr: float = 3e-4,
    seed: int = 0,
    interactive: InteractiveImitation | None = None,
    pairing: TargetPairing | None = None,
    device: torch.device | str = "cpu",
    name: str = "reader",
    log: Callable[[str], None] = logger.info,
) -> nn.Module:
    """Train `model` (any reader with `memory`, `forward` and `rollout_player`) on the given rows.

    Each batch's record holds `n_record` episodes, or a size drawn from `record_sizes`, so that one model
    is trained for every record length it will be read from.
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(rows) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.05)
    g = torch.Generator().manual_seed(seed)
    rows = torch.tensor(rows)
    n_rec, n_tgt_all = records["state"].shape[1], targets["state"].shape[1]
    if pairing is not None:
        g_pair = torch.Generator().manual_seed(pairing.seed)
        n_eligible = n_short = n_paired = 0

    for epoch in range(epochs):
        perm = rows[torch.randperm(len(rows), generator=g)]
        total = entropy_total = 0.0
        n_batches = 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            k = (
                n_record
                if record_sizes is None
                else int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
            )
            ctx = torch.randperm(n_rec, generator=g)[:k]
            if pairing is None:
                tgt = torch.randperm(n_tgt_all, generator=g)[:n_targets]
            else:
                torch.randperm(pairing.n_default_targets, generator=g)  # keep the default stream
                tgt, n_ok = _paired_targets(pairing, sel, ctx, n_targets, g_pair)
                n_eligible += float(n_ok.float().mean())
                n_short += float((n_ok < n_targets).float().mean())
                n_paired += 1

            memory = model.memory(*_pick(records, sel, ctx, device))
            s, a, o = _pick(targets, sel, tgt, device)
            mu, log_std, entropy = model(memory, s, a, o)
            loss = gaussian_nll(mu, log_std, a)

            if interactive is not None:
                loss = loss + _interactive_loss(model, memory, sel, ctx, epoch, epochs, interactive, pairing, g,
                                                g_pair if pairing is not None else None, device)  # fmt: skip

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
            entropy_total += float(entropy)
            n_batches += 1

        if epoch % 20 == 0 or epoch == epochs - 1:
            log(
                f"{name} epoch {epoch:4d}: target nll {total / n_batches:.4f}"
                f"  attention entropy {entropy_total / n_batches:.2f}"
            )
            if pairing is not None:
                log(f"{name} paired targets: {n_eligible / n_paired:.2f} eligible per row, "
                    f"{n_short / n_paired:.3f} of rows with fewer than {n_targets}")  # fmt: skip
    model.eval()
    return model


def _interactive_loss(
    model, memory, sel, ctx, epoch, epochs, cfg: InteractiveImitation, pairing, g, g_pair, device
) -> Tensor:
    condition = cfg.draw_condition(g)
    if pairing is not None:  # a condition of the record, shared by the rows of a batch
        rc = pairing.record_condition[sel][:, ctx]
        if not bool((rc.sort(1).values == rc[:1].sort(1).values).all()):
            raise ValueError("rows of a batch hold records under different conditions")
        options = sorted(set(rc[0].tolist()))
        condition = options[int(torch.randint(len(options), (1,), generator=g_pair))]
    with torch.no_grad():
        s, a, o, label = mixture_rollout(
            model.rollout_player(memory, cfg.copies), cfg, sel, cfg.beta(epoch, epochs), g, condition, device
        )
    mu, log_std, _ = model(memory, s, a, o)
    return gaussian_nll(mu, log_std, label)
