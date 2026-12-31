"""Training the prisoner's dilemma reader, and tuning its memory on a record.

The reader is trained by imitation across the population: k probe records in context (k drawn per
batch), binary cross-entropy on the strategy's moves in n_targets other matches. The learning rate warms
up linearly over the first 5% of training and then decays on a cosine, on progress = max(step / steps,
elapsed / time_limit), so a time budget still completes the schedule.

With interactive imitation (DAgger) each batch's synthetic strategies, whose defection probability is
known in any state, also play matches driven by a mixture of their clone and themselves, and the reader
is trained on the true probabilities in the states reached. Library strategies can serve as oracles
too, since their code answers with a move in any state.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from playread.data.ipd import IPDData
from playread.games.ipd import LibraryPlayer, play
from playread.models.ipd import IPDReader, IPDReaderPlayer, Memory
from playread.strategies.ipd import Population, SyntheticPlayer

logger = logging.getLogger(__name__)


@dataclass
class IPDInteractive:
    """Settings of interactive imitation.

    Args:
        population: parameters of the synthetic training strategies (the rows of the dataset).
        opponents: synthetic strategies the matches are played against.
        copies: matches per strategy and batch.
        beta_fraction: share of training over which the true strategy's share falls from 1 to 0.
        library_oracle: library strategies of the batch take part as oracles too.
    """

    population: Population
    opponents: Population
    copies: int = 2
    beta_fraction: float = 0.5
    library_oracle: bool = True


class _TrueStrategies:
    """The true strategies of a batch as one player: n_lib library strategies first, then synthetic ones."""

    def __init__(self, library: LibraryPlayer, synthetic: SyntheticPlayer, n_lib: int):
        self.library, self.synthetic, self.n_lib = library, synthetic, n_lib

    def reset(self, n: int, device) -> None:
        if self.n_lib:
            self.library.reset(self.n_lib, device)
        self.synthetic.reset(n - self.n_lib, device)

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        nl = self.n_lib
        ps = self.synthetic.p_defect(t, me[nl:], op[nl:])
        return torch.cat([self.library.p_defect(t, me[:nl], op[:nl]), ps]) if nl else ps

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        nl = self.n_lib
        if nl:
            self.library.observe(t, a_me[:nl], a_op[:nl])
        self.synthetic.observe(t, a_me[nl:], a_op[nl:])


class MixturePlayer:
    """Plays the true strategy's move with probability beta, else the clone's, and records the true
    strategy's defection probability at every turn as the label."""

    def __init__(self, clone, true, beta: float):
        self.clone, self.true, self.beta = clone, true, beta
        self.labels: list[Tensor] = []

    def reset(self, n: int, device) -> None:
        self.clone.reset(n, device)
        self.true.reset(n, device)
        self.labels = []

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        pt = self.true.p_defect(t, me, op)
        self.labels.append(pt)
        pc = self.clone.p_defect(t, me, op)
        return self.beta * pt + (1.0 - self.beta) * pc

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        self.clone.observe(t, a_me, a_op)
        self.true.observe(t, a_me, a_op)


def _interactive_loss(
    net: IPDReader,
    memory: Memory,
    batch: dict,
    cfg: IPDInteractive,
    beta: float,
    generator: torch.Generator,
    device,
    autocast: bool,
) -> Tensor:
    copies = cfg.copies
    si, li, n_lib = batch["syn_rows"], batch["lib_rows"], int(batch["n_lib"])
    n_all = n_lib + si.numel()
    with torch.no_grad():
        synthetic = SyntheticPlayer(cfg.population, si.repeat_interleave(copies).cpu())
        if n_lib and cfg.library_oracle:
            seeds = torch.randint(0, 2**31 - 1, (n_lib * copies,), generator=generator)
            true = _TrueStrategies(LibraryPlayer(li.repeat_interleave(copies).cpu(), seeds), synthetic, n_lib * copies)
            rows = slice(0, n_all)
        else:
            true, rows = synthetic, slice(n_lib, n_all)
        clone = IPDReaderPlayer(net, tuple(z[rows].detach() for z in memory), copies)
        n = (rows.stop - rows.start) * copies
        n_opp_pop = cfg.opponents["family"].shape[0]
        opp = SyntheticPlayer(cfg.opponents, torch.randint(0, n_opp_pop, (n,), generator=generator))
        driver = MixturePlayer(clone, true, beta)
        gp = torch.Generator(device=device)
        gp.manual_seed(int(torch.randint(0, 2**62, (1,), generator=generator)))
        me, op = play(driver, opp, n, device=device, generator=gp)
        nr = n // copies
        labels = torch.stack(driver.labels, 1).view(nr, copies, -1)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast):
        logits = net(tuple(z[rows] for z in memory), me.view(nr, copies, -1), op.view(nr, copies, -1))
    return F.binary_cross_entropy_with_logits(logits.float(), labels)


def train_reader(
    net: IPDReader,
    data: IPDData,
    *,
    steps: int = 3000,
    batch_size: int = 48,
    n_targets: int = 4,
    record_sizes: Sequence[int] = (1, 2, 3, 4, 5, 6),
    lr: float = 6e-4,
    seed: int = 0,
    time_limit: float | None = None,
    interactive: IPDInteractive | None = None,
    autocast: bool = True,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
    log_every: int = 200,
) -> list[tuple[int, float, float]]:
    """Returns (step, bce, accuracy) at every log line. `autocast` uses bf16 on CUDA."""
    net.to(device)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    g = torch.Generator().manual_seed(seed)
    autocast = autocast and str(device).startswith("cuda")
    t0 = time.time()
    tot = acc = 0.0
    nb = 0
    hist = []
    for it in range(steps):
        prog = it / steps if time_limit is None else max(it / steps, (time.time() - t0) / time_limit)
        if prog >= 1.0:
            log(f"  time budget reached at step {it}")
            break
        f = prog / 0.05 if prog < 0.05 else 0.5 * (1 + math.cos(math.pi * (prog - 0.05) / 0.95))
        for group in opt.param_groups:
            group["lr"] = lr * max(f, 0.02)
        k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
        b = data.batch(batch_size, k, n_targets, g)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast):
            memory = net.memory(b["ctx_me"], b["ctx_op"], b["ctx_mask"])
            logit = net(memory, b["tgt_me"], b["tgt_op"])
        loss = F.binary_cross_entropy_with_logits(logit.float(), b["tgt_me"].float())
        if interactive is not None:
            beta = max(0.0, 1.0 - prog / max(1e-9, interactive.beta_fraction))
            loss = loss + _interactive_loss(net, memory, b, interactive, beta, g, device, autocast)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += float(loss)
        acc += float(((logit > 0).float() == b["tgt_me"].float()).float().mean())
        nb += 1
        if (it + 1) % log_every == 0 or it == steps - 1:
            log(
                f"  step {it + 1:5d}/{steps}  bce {tot / nb:.4f}  acc {acc / nb:.4f}  "
                f"lr {opt.param_groups[0]['lr']:.2e}  {time.time() - t0:.0f}s"
            )
            hist.append((it + 1, tot / nb, acc / nb))
            tot = acc = 0.0
            nb = 0
    net.eval()
    return hist


def tune_memory(
    net: IPDReader,
    me: Tensor,
    op: Tensor,
    mask: Tensor,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device | str = "cpu",
) -> Memory:
    """Tune the memory entries on the record itself, the weights fixed: with one probe match hidden from
    the memory at a time, minimize the cross-entropy of the strategy's moves in it. steps = 0 is the
    plain read."""
    me, op, mask = me.to(device), op.to(device), mask.to(device)
    with torch.no_grad():
        mem, km, c = net.memory(me, op, mask)
    if steps <= 0:
        return mem, km, c
    n, k, T = me.shape
    v = mem.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    g = torch.Generator().manual_seed(seed)

    def summary(vv, kk):
        return (vv * kk[..., None]).sum(1) / kk.sum(1, keepdim=True).clamp(min=1)

    with torch.enable_grad():
        for _ in range(steps):
            t = int(torch.randint(k, (1,), generator=g))
            kt = km.clone()
            kt[:, t * T : (t + 1) * T] = False
            row = mask[:, t] & (kt.sum(1) > 0)  # match t is valid and something remains in the memory
            if not bool(row.any()):
                continue
            lg = net((v[row], kt[row], summary(v[row], kt[row])), me[row, t : t + 1], op[row, t : t + 1])
            loss = F.binary_cross_entropy_with_logits(lg, me[row, t : t + 1].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    v = v.detach()
    return v, km, summary(v, km)
