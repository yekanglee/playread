"""Closed-loop error of an inferred policy: where the reader is wrong, on whose states.

The readers of the full results table trained on 500 strategies without interactive imitation read the full
18-episode record of every test strategy. In matches against 25 pool opponents, the action error of the
inferred policy (its mean action against the noise-free action of the true strategy in the same state and
history) is measured at every step in three modes:
  true         the true strategy drives the match, so the error is one-step, on the states it visits
  clone-det    the inferred mean action drives it, so the error is on the states the inferred policy reaches
  clone-stoch  the inferred sampled action drives it, as in scoring
Behavioral cloning (one MLP per strategy, 1000 steps, weight decay 0.1) is measured the same way. Each reader
is also scored with mean actions (k18-det) before the measurement.

    python experiments/hill/diagnosis.py --readers playread,bc
"""

from __future__ import annotations

import argparse
import os
from functools import partial

import numpy as np
import torch
from torch import Tensor

from playread.baselines.bc import fit_bc
from playread.data.hill import build_hill_data
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_table
from playread.games.hill import ACTION_DIM, STANDARD_CONDITION, make_env
from playread.models.playread import PlayRead, PlayReadPlayer, repeat_memory
from playread.strategies.hill import ScriptedPolicy
from playread.utils import setup

CHECKPOINT = "checkpoints/hill/playread_flat-L1_x0_d128_l4_ep300_ts{seed}.ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readers", default="playread,bc")
    p.add_argument("--seeds", default="0,1,2", help="training seeds of the PlayRead checkpoints")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--n_opponents", type=int, default=25, help="pool opponents of the error matches")
    p.add_argument("--error_starts", type=int, default=4, help="starts per opponent in the error matches")
    p.add_argument("--n_starts", type=int, default=8, help="starts of the k18-det score")
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--bc_steps", type=int, default=1000)
    p.add_argument("--bc_weight_decay", type=float, default=0.1)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="results/hill/diagnosis.pt", help="k18-det scores")
    p.add_argument("--errors", default="results/hill/diagnosis_errors.pt", help="per-step action errors")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class MeanPlayRead(PlayReadPlayer):
    """PlayRead's mean action and log std, without sampling."""

    def mean_std(self, s: Tensor, seat: int) -> tuple[Tensor, Tensor]:
        m = self.model
        self.seat, self.last_state = seat, s
        read, _ = m.xattn(m.keys(self.buffer[:, None], s[:, None, m.layout.condition]), self.key_parts, self.values)
        prev_own = self.prev_own if m.own_actions else torch.zeros_like(self.prev_own)
        h = m.gpt.step(torch.cat([s, prev_own, self.prev_opp], -1), m.r_proj(read[:, 0]) + self.identity,
                       self.caches, self.t)  # fmt: skip
        out = m.head(h)
        return out[:, :ACTION_DIM], out[:, ACTION_DIM:].clamp(-4.0, 1.0)


class MeanBC:
    """All per-strategy cloning networks at once: batch row b is strategy b % n."""

    def __init__(self, nets: list[torch.nn.Sequential]):
        linear = [[m for m in net if isinstance(m, torch.nn.Linear)] for net in nets]
        self.weights = [torch.stack([lin[q].weight for lin in linear]) for q in range(3)]
        self.biases = [torch.stack([lin[q].bias for lin in linear]) for q in range(3)]

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        self.rows = torch.arange(batch_size, device=device) % self.weights[0].shape[0]

    def mean_std(self, s: Tensor, seat: int) -> tuple[Tensor, None]:
        x = s
        for q in range(3):
            x = torch.bmm(self.weights[q][self.rows], x[:, :, None])[:, :, 0] + self.biases[q][self.rows]
            if q < 2:
                x = torch.nn.functional.gelu(x)
        return x, None

    def observe(self, *args) -> None:
        pass


class ErrorProbe:
    """Drives the match with the true strategy or the clone and records the clone's action error per step.

    `params` and `noise` hold one entry per batch row: the true strategy and its action noise."""

    def __init__(self, clone, mode: str, params: list[dict], noise: Tensor, max_force: float, device: str):
        self.clone, self.mode, self.max_force = clone, mode, max_force
        self.true = ScriptedPolicy([dict(p, noise=0.0) for p in params], device)
        self.noise = noise

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        self.clone.reset(batch_size, device)
        self.true.reset(batch_size, device)
        self.error, self.variance = [], []

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        mu, log_std = self.clone.mean_std(s, seat)
        target = self.true(s, seat)
        f = self.max_force
        self.error.append(((mu.clamp(-f, f) - target.clamp(-f, f)) ** 2).sum(-1))
        if log_std is not None:
            self.variance.append(torch.exp(2 * log_std).sum(-1))
        if self.mode == "true":
            return target + self.noise[:, None] * torch.randn_like(target)
        if self.mode == "clone-det":
            return mu
        return mu + torch.exp(log_std) * torch.randn_like(mu)

    def observe(self, *args) -> None:
        self.clone.observe(*args)
        self.true.observe(*args)


def action_errors(
    make_clone,
    mode: str,
    condition: int,
    opponents: list[dict],
    test_params: list[dict],
    noise: Tensor,
    max_force: float,
    starts: int,
    horizon: int,
    device: str,
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-step action error and model variance [n, horizon] and margins [n, len(opponents)] of one mode."""
    n = len(test_params)
    B = n * starts
    env = make_env(condition, device=device)
    generator = torch.Generator(device=device).manual_seed(3000 + condition)
    err, var, margin = torch.zeros(n, horizon), torch.zeros(n, horizon), torch.zeros(n, len(opponents))
    for j, q in enumerate(opponents):
        with torch.no_grad():
            probe = ErrorProbe(make_clone(), mode, test_params * starts, noise.repeat(starts), max_force, device)
            m = env.match(probe, ScriptedPolicy([q] * B, device), B, hard=True, generator=generator)
        err += torch.stack(probe.error, 1).view(starts, n, horizon).mean(0).cpu() / len(opponents)
        if probe.variance:
            var += torch.stack(probe.variance, 1).view(starts, n, horizon).mean(0).cpu() / len(opponents)
        margin[:, j] = m.view(starts, n).mean(0).cpu()
    return err, var, margin


def main() -> None:
    a = parse_args()
    log = setup()
    data = build_hill_data(device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out, truth, data.test_families, log.info)
    errors = torch.load(a.errors, weights_only=False) if os.path.exists(a.errors) else {}
    conditions = [int(x) for x in a.conditions.split(",")]
    n_test, horizon = len(data.test_rows), data.records["state"].shape[2]
    full = {k: data.records[k][data.test_rows] for k in ("state", "action", "opp_action")}
    test_params = [data.population[i]["params"] for i in data.test]
    noise = torch.tensor([p["noise"] for p in test_params], device=a.device)
    opponents = [data.population[i]["params"] for i in data.pool]
    error_opponents = [
        opponents[j] for j in np.random.default_rng(11).choice(len(opponents), a.n_opponents, replace=False)
    ]
    max_force = make_env(STANDARD_CONDITION, device=a.device).rules.max_force

    def measure(name: str, make_clone, modes: list[str]) -> None:
        for c in conditions:
            for mode in modes:
                key = f"{name}|{c}|{mode}"
                if key in errors:
                    continue
                err, var, margin = action_errors(make_clone, mode, c, error_opponents, test_params, noise, max_force,
                                                 a.error_starts, horizon, a.device)  # fmt: skip
                errors[key] = dict(err=err, var=var, margin=margin)
                torch.save(errors, a.errors)
                log.info("%20s condition %d %11s: action error %.4f (t<10 %.4f, t>=90 %.4f)", name, c, mode,
                         float(err.mean()), float(err[:, :10].mean()), float(err[:, 90:].mean()))  # fmt: skip

    for reader in a.readers.split(","):
        if reader == "bc":
            nets = [fit_bc(full["state"][i], full["action"][i], steps=a.bc_steps, weight_decay=a.bc_weight_decay,
                           device=a.device).net for i in range(n_test)]  # fmt: skip
            log.info("bc: %d networks fitted", n_test)
            measure("bc", partial(MeanBC, nets), ["true", "clone-det"])
            continue
        for seed in map(int, a.seeds.split(",")):
            name = f"playread_ts{seed}"
            model = PlayRead(keys="flat", window=1, d=a.d, dk=a.d // 2, layers=a.layers).to(a.device)
            model.load_state_dict(torch.load(a.checkpoint.format(seed=seed), map_location=a.device))
            model.eval()
            with torch.no_grad():
                read = model.memory(
                    full["state"].to(a.device), full["action"].to(a.device), full["opp_action"].to(a.device)
                )
            scoring = repeat_memory(read, a.n_starts)
            for c in conditions:
                if not store.has(f"{name}@k18-det", c):
                    with torch.no_grad():
                        pred = payoff_table(partial(model.player, scoring, True), n_test, opponents, c, a.n_starts,
                                            device=a.device)  # fmt: skip
                    store.add(f"{name}@k18-det", c, pred)
            probing = repeat_memory(read, a.error_starts)
            measure(name, partial(MeanPlayRead, model, probing), ["true", "clone-det", "clone-stoch"])
    log.info("done")


if __name__ == "__main__":
    main()
