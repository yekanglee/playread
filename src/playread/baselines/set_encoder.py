"""Two readers that store the record outside an episodic memory.

Set encoder (TAO / OMIS style): a transformer over the recorded steps is pooled into one opponent
    embedding, which conditions a Markov policy.
Fine-tuned BC (Maia4All style): one policy is pretrained on the whole training population and then
    fine-tuned on each new strategy's record, so the strategy is stored in weights.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from playread.baselines.neural_process import STATE_DIM, SetBlock, context_points
from playread.data.hill import Record
from playread.games.hill import ACTION_DIM
from playread.training.interactive import InteractiveImitation, mixture_rollout

logger = logging.getLogger(__name__)


class SetEncoderReader(nn.Module):
    def __init__(self, d: int = 256, layers: int = 2, heads: int = 8, out: int = 128, state_dim: int = STATE_DIM):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(state_dim + ACTION_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.sa = nn.ModuleList([SetBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out)
        self.dec = nn.Sequential(
            nn.Linear(out + state_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, ACTION_DIM)
        )

    def embed(self, states: Tensor, actions: Tensor) -> Tensor:
        """Context points states [n, N, F], actions [n, N, 2] -> one vector per strategy [n, out]."""
        r = self.inp(torch.cat([states, actions], -1))
        for block in self.sa:
            r = block(r)
        return self.proj(self.ln(r).mean(1))

    def act(self, z: Tensor, s: Tensor) -> Tensor:
        """z [n, out], states s [n, T, F] -> actions [n, T, 2]."""
        return self.dec(torch.cat([z[:, None].expand(-1, s.shape[1], -1), s], -1))


class SetEncoderPolicy:
    """Plays n strategies at once; batch row b is strategy b % n."""

    def __init__(self, model: SetEncoderReader, z: Tensor):
        self.model, self.z, self.n = model, z, z.shape[0]

    def reset(self, batch_size: int, device) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        B = s.shape[0]
        x = s.view(B // self.n, self.n, -1).transpose(0, 1)
        return self.model.act(self.z, x).transpose(0, 1).reshape(B, -1)

    def observe(self, *args) -> None:
        pass


def train_set_encoder(
    records: Record,
    targets: Record,
    rows: Sequence[int],
    *,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 0,
    record_sizes: Sequence[int] = (1, 2, 3, 6, 12, 18),
    max_points: int = 1024,
    d: int = 256,
    layers: int = 2,
    heads: int = 8,
    out: int = 128,
    interactive: InteractiveImitation | None = None,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> SetEncoderReader:
    torch.manual_seed(seed)
    model = SetEncoderReader(d, layers, heads, out, records["state"].shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(rows) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    rows = torch.tensor(rows)
    g = torch.Generator().manual_seed(seed)
    Sc, Ac, St, At = records["state"], records["action"], targets["state"], targets["action"]
    if interactive is not None:
        # The published runs of this baseline played its interactive matches under the published rules.
        interactive = dataclasses.replace(interactive, random_rules=False)
    for epoch in range(epochs):
        perm = rows[torch.randperm(len(rows), generator=g)]
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
            ctx = torch.randperm(Sc.shape[1], generator=g)[:k]
            cs, ca = context_points(Sc[sel][:, ctx], Ac[sel][:, ctx], max_points, g)
            z = model.embed(cs.to(device), ca.to(device))
            loss = ((model.act(z, St[sel].flatten(1, 2).to(device)) - At[sel].flatten(1, 2).to(device)) ** 2).mean()
            if interactive is not None:
                cfg = interactive
                with torch.no_grad():
                    s_on, _, _, labels = mixture_rollout(
                        SetEncoderPolicy(model, z.detach()), cfg, sel, cfg.beta(epoch, epochs), g,
                        cfg.draw_condition(g), device,
                    )  # fmt: skip
                loss = loss + ((model.act(z, s_on.flatten(1, 2)) - labels.flatten(1, 2)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
            n_batches += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            log(f"set encoder epoch {epoch}: mse {total / n_batches:.4f}")
    model.requires_grad_(False)
    return model.eval()


def set_encoder_embed(
    model: SetEncoderReader,
    states: Tensor,
    actions: Tensor,
    max_points: int,
    seed: int,
    device: torch.device | str,
    chunk: int = 50,
) -> Tensor:
    """Records [n, k, T, ...] -> embeddings [n, out], with context points drawn from `seed`."""
    cs, ca = context_points(states, actions, max_points, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        return torch.cat(
            [
                model.embed(cs[c0 : c0 + chunk].to(device), ca[c0 : c0 + chunk].to(device))
                for c0 in range(0, len(cs), chunk)
            ]
        )


def pretrain_policy(
    targets: Record,
    rows: Sequence[int],
    *,
    hidden: int = 256,
    layers: int = 3,
    epochs: int = 30,
    batch_size: int = 4096,
    lr: float = 1e-3,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] = logger.info,
) -> nn.Sequential:
    """One state -> action policy for the whole population, trained on every training strategy's steps."""
    torch.manual_seed(seed)
    state_dim = targets["state"].shape[-1]
    modules = [nn.Linear(state_dim, hidden), nn.GELU()]
    for _ in range(layers - 1):
        modules += [nn.Linear(hidden, hidden), nn.GELU()]
    net = nn.Sequential(*modules, nn.Linear(hidden, ACTION_DIM)).to(device)
    x = targets["state"][rows].reshape(-1, state_dim)
    y = targets["action"][rows].reshape(-1, ACTION_DIM)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        perm = torch.randperm(x.shape[0], generator=g)
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            i = perm[b0 : b0 + batch_size]
            loss = ((net(x[i].to(device)) - y[i].to(device)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            n_batches += 1
        if epoch % 10 == 0 or epoch == epochs - 1:
            log(
                f"pretrained policy epoch {epoch}: mse {total / n_batches:.4f}"
                f" ({x.shape[0]} steps, {len(rows)} strategies)"
            )
    return net


def finetune_policy(
    net: nn.Module,
    states: Tensor,
    actions: Tensor,
    steps: int = 300,
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """A copy of the pretrained policy, fine-tuned on one strategy's record (states [R, T, F])."""
    m = copy.deepcopy(net).to(device)
    x, y = states.reshape(-1, states.shape[-1]).to(device), actions.reshape(-1, ACTION_DIM).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        ((m(x) - y) ** 2).mean().backward()
        opt.step()
    m.requires_grad_(False)
    return m
