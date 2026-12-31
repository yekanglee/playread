"""Fine-tuning population-trained readers on a population of scripted strategies and trained agents.

Every reader keeps its original objective:

    playread, context_window   NLL of the actions of 6 target episodes, plus interactive imitation
    prompt_dt                  MSE on K-step windows of the target episodes, offline as published
    cnp, anp, set_encoder      MSE on all target steps, plus interactive imitation

Interactive imitation is the same for all: `copies` matches per strategy and batch against random
scripted training opponents under a random training condition, driven by a per-step mixture of the reader
and the strategy itself (scripted rule or agent), with the strategy's share falling linearly from 1 to 0
over the first `beta_epochs`. Optimizer, batch size, record sizes and gradient clipping are shared.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from playread.baselines.neural_process import ANPPolicy, CNPPolicy, context_points
from playread.baselines.set_encoder import SetEncoderPolicy
from playread.data.hill import Record
from playread.games.hill import TRAIN_CONDITIONS, HillPolicy, make_env
from playread.models.layers import gaussian_nll
from playread.rl.protocol import MixedPopulation
from playread.strategies.hill import ScriptedPolicy
from playread.training.interactive import MixturePolicy

logger = logging.getLogger(__name__)

RECORD_SIZES = (1, 2, 3, 6, 12, 18)


def population_rollout(
    player: HillPolicy,
    population: MixedPopulation,
    sel: Tensor,
    opponent_rows: Tensor,
    copies: int,
    beta: float,
    generator: torch.Generator,
    device: torch.device | str,
    max_force: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """`training.interactive.mixture_rollout` with population members as the true strategies.

    `player` plays len(sel) * copies matches, row b playing population row sel[b % len(sel)], against
    scripted opponents from opponent_rows. Returns states, own actions, opponent actions and labels, each
    [len(sel), copies, T, ...].
    """
    n = len(sel)
    batch = n * copies
    condition = int(TRAIN_CONDITIONS[int(torch.randint(len(TRAIN_CONDITIONS), (1,), generator=generator))])
    opp_rows = opponent_rows[torch.randint(len(opponent_rows), (batch,), generator=generator)]
    opponent = ScriptedPolicy([population.params[int(r)] for r in opp_rows], device)
    driver = MixturePolicy(player, population.policy([int(r) for r in sel] * copies), beta, max_force)
    with torch.no_grad():
        make_env(condition, device=device).match(driver, opponent, batch, hard=True)

    def stack(x: list[Tensor]) -> Tensor:
        return torch.stack(x, 1).view(copies, n, -1, x[0].shape[-1]).transpose(0, 1)

    return stack(driver.states), stack(driver.own), stack(driver.opp), stack(driver.labels)


def _mse(a: Tensor, b: Tensor) -> Tensor:
    return ((a - b) ** 2).mean()


def finetune_reader(
    kind: str,
    model: nn.Module,
    records: Record,
    targets: Record,
    epoch_rows: Callable[[int], Sequence[int]],
    population: MixedPopulation,
    opponent_rows: Sequence[int],
    *,
    epochs: int,
    seed: int,
    device: torch.device | str,
    on_epoch: Callable[[nn.Module, int], None] | None = None,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    copies: int = 2,
    beta_epochs: int = 10,
    batch_size: int = 32,
    max_points: int = 1024,
    max_force: float = 1.0,
    n_targets: int = 6,
    log: Callable[[str], None] = logger.info,
) -> nn.Module:
    """Fine-tune a reader for `epochs` epochs; epoch_rows(epoch) gives the training rows of each epoch
    (1-based) and on_epoch(model, epoch) runs after every epoch. AdamW with a constant learning rate."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model.requires_grad_(True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    Sr, Ar, Or = records["state"], records["action"], records["opp_action"]
    St, At, Ot = targets["state"], targets["action"], targets["opp_action"]
    n_rec, n_tgt_rec = Sr.shape[1], St.shape[1]
    opponent_rows = torch.as_tensor(opponent_rows)

    def on_policy(player: HillPolicy, sel: Tensor, beta: float):
        return population_rollout(player, population, sel, opponent_rows, copies, beta, g, device, max_force)

    for epoch in range(1, epochs + 1):
        rows = torch.as_tensor(epoch_rows(epoch))
        perm = rows[torch.randperm(len(rows), generator=g)]
        beta = max(0.0, 1.0 - (epoch - 1) / max(1, beta_epochs))
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            k = int(RECORD_SIZES[int(torch.randint(len(RECORD_SIZES), (1,), generator=g))])
            ic = torch.randperm(n_rec, generator=g)[:k]
            rec = [x[sel][:, ic] for x in (Sr, Ar, Or)]
            if kind in ("playread", "context_window"):
                it = torch.randperm(n_tgt_rec, generator=g)[:n_targets]
                tgt = [x[sel][:, it].to(device) for x in (St, At, Ot)]
                memory = model.memory(*(x.to(device) for x in rec))
                mu, log_std, _ = model(memory, *tgt)
                loss = gaussian_nll(mu, log_std, tgt[1])
                with torch.no_grad():
                    player = model.rollout_player(memory, copies)
                s_on, a_on, o_on, labels = on_policy(player, sel, beta)
                mu_on, log_std_on, _ = model(memory, s_on, a_on, o_on)
                loss = loss + gaussian_nll(mu_on, log_std_on, labels)
            elif kind == "prompt_dt":
                it = torch.randperm(n_tgt_rec, generator=g)[:n_targets]
                T = St.shape[2]
                starts = torch.randint(-model.K + 1, T - model.K + 1, (len(sel), n_targets, 5), generator=g)
                starts = starts.clamp(min=0).to(device)
                cache = model.memory(*(x.to(device) for x in rec), generator=g)
                pred, true = model(cache, *(x[sel][:, it].to(device) for x in (St, At, Ot)), starts)
                loss = _mse(pred, true)
            elif kind == "cnp":
                r = model.embed(rec[0].flatten(1, 2).to(device), rec[1].flatten(1, 2).to(device))
                loss = _mse(model(r, St[sel].flatten(1, 2).to(device)), At[sel].flatten(1, 2).to(device))
                with torch.no_grad():
                    player = CNPPolicy(model, r.detach().repeat(copies, 1))
                s_on, _, _, labels = on_policy(player, sel, beta)
                loss = loss + _mse(model(r, s_on.flatten(1, 2)), labels.flatten(1, 2))
            elif kind == "anp":
                cs, ca = context_points(rec[0], rec[1], max_points, g)
                ctx = model.context(cs.to(device), ca.to(device))
                loss = _mse(model.read(ctx, St[sel].flatten(1, 2).to(device)), At[sel].flatten(1, 2).to(device))
                s_on, _, _, labels = on_policy(ANPPolicy(model, tuple(c.detach() for c in ctx)), sel, beta)
                loss = loss + _mse(model.read(ctx, s_on.flatten(1, 2)), labels.flatten(1, 2))
            elif kind == "set_encoder":
                cs, ca = context_points(rec[0], rec[1], max_points, g)
                z = model.embed(cs.to(device), ca.to(device))
                loss = _mse(model.act(z, St[sel].flatten(1, 2).to(device)), At[sel].flatten(1, 2).to(device))
                s_on, _, _, labels = on_policy(SetEncoderPolicy(model, z.detach()), sel, beta)
                loss = loss + _mse(model.act(z, s_on.flatten(1, 2)), labels.flatten(1, 2))
            else:
                raise ValueError(f"unknown reader {kind!r}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss)
            n_batches += 1
        log(f"{kind} fine-tuning epoch {epoch}/{epochs}: loss {total / n_batches:.4f} (beta {beta:.2f}, "
            f"{len(rows)} rows)")  # fmt: skip
        if on_epoch is not None:
            on_epoch(model, epoch)
    model.eval()
    model.requires_grad_(False)
    return model
