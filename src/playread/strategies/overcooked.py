"""Overcooked strategies: populations of small MLP policies with stacked weights.

Both kinds of strategies in the populations are MLPs 104 -> 64 -> 64 -> 6 on the featurization, stored as
one bank with weights [N, in, out] so that a batch of games played by many agents costs one bmm per layer:

- PPO self-play agents, at checkpoints along training;
- behavioral-cloning human proxies (Carroll et al., 2019), which play with the unstuck rule of the original
  human_aware_rl: if the player's position and orientation have not changed for 3 steps, the actions it
  took in them are removed from its distribution, which is renormalized.

A strategy is one agent's weights and its unstuck flag. PPO agents train by self-play, both seats played by
the same agent, on the soups delivered plus a shaping coefficient (annealed linearly to 0) times the shaped
rewards; gradients are clipped per agent, so the N agents of a bank are N independent runs.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.games.overcooked.env import N_ACTIONS, N_FEATURES, Overcooked, State, rollout

logger = logging.getLogger(__name__)


def feature_scale(device: torch.device | str = "cpu") -> Tensor:
    """Fixed per-feature scale: one-hots 1, offsets and positions 4, onion counts 3, cooking time 20."""
    player = [1.0] * 8 + [4.0] * 8 + [3.0, 1.0] + [4.0] * 4
    pot = [1.0] * 5 + [3.0, 1.0, 20.0, 4.0, 4.0]
    own = player + pot + pot + [1.0] * 4
    scale = own + own + [4.0] * 4 + [4.0] * 8
    assert len(scale) == N_FEATURES
    return torch.tensor(scale, device=device)


class PolicyBank(nn.Module):
    """N actor (and optionally critic) MLPs with weights [N, in, out].

    Agent k's layers are initialized orthogonally from its own seed, so an agent's initial weights do not
    depend on the other agents in the bank.
    """

    def __init__(self, n: int, hidden: int = 64, seeds: Sequence[int] | None = None, critic: bool = True):
        super().__init__()
        self.n, self.hidden, self.has_critic = n, hidden, critic
        seeds = list(range(n)) if seeds is None else list(seeds)
        nets = {"a": [(N_FEATURES, hidden, math.sqrt(2)), (hidden, hidden, math.sqrt(2)), (hidden, N_ACTIONS, 0.01)]}
        if critic:
            nets["c"] = [(N_FEATURES, hidden, math.sqrt(2)), (hidden, hidden, math.sqrt(2)), (hidden, 1, 1.0)]
        for net, layers in nets.items():
            for l, (d_in, d_out, gain) in enumerate(layers, 1):
                W = torch.empty(n, d_in, d_out)
                for k in range(n):
                    g = torch.Generator().manual_seed(int(seeds[k]) * 101 + (0 if net == "a" else 50) + l)
                    w = torch.empty(d_out, d_in)
                    nn.init.orthogonal_(w, gain=gain, generator=g)
                    W[k] = w.T
                setattr(self, f"{net}W{l}", nn.Parameter(W))
                setattr(self, f"{net}b{l}", nn.Parameter(torch.zeros(n, d_out)))
        self.register_buffer("scale", feature_scale())

    def _mlp(self, x: Tensor, net: str, ids: Tensor) -> Tensor:
        x = x / self.scale
        for l in (1, 2, 3):
            x = torch.baddbmm(getattr(self, f"{net}b{l}")[ids].unsqueeze(1), x, getattr(self, f"{net}W{l}")[ids])
            if l < 3:
                x = torch.tanh(x)
        return x

    def logits(self, x: Tensor, ids: Tensor) -> Tensor:
        """x [n, L, N_FEATURES] played by agents ids [n] -> [n, L, N_ACTIONS]."""
        return self._mlp(x, "a", ids)

    def value(self, x: Tensor, ids: Tensor) -> Tensor:
        return self._mlp(x, "c", ids)[..., 0]

    def agent_state(self, i: int) -> dict[str, Tensor]:
        return {k: v[i].detach().clone().cpu() for k, v in self.state_dict().items() if k != "scale"}

    @staticmethod
    def from_states(states: Sequence[dict[str, Tensor]], device: torch.device | str = "cpu") -> PolicyBank:
        bank = PolicyBank(len(states), hidden=states[0]["aW1"].shape[1], critic="cW1" in states[0])
        bank.load_state_dict({**{k: torch.stack([s[k] for s in states]) for k in states[0]}, "scale": feature_scale()})
        return bank.to(device)


def actor_states(states: Sequence[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
    """Drop critic weights, so that PPO agents and proxies fit in one bank."""
    return [{k: v for k, v in s.items() if k.startswith("a")} for s in states]


def remove_and_renormalize(p: Tensor, mask: Tensor) -> Tensor:
    """Remove the actions in mask from the distributions p [B, 6] (Action.remove_indices_and_renormalize)."""
    q = p.masked_fill(mask, 0.0)
    total = q.sum(-1, keepdim=True)
    uniform = (~mask).float() / (~mask).float().sum(-1, keepdim=True).clamp(min=1)
    return torch.where(total > 1e-8, q / total.clamp(min=1e-12), uniform)


class BankPolicy:
    """Plays games with a bank: row b is played by agent rows[b], with the unstuck rule where stuck[b].

    With group > 1 the rows come in consecutive blocks of `group` rows played by the same agent, and each
    agent's weights are gathered once per block.
    """

    def __init__(
        self,
        bank: PolicyBank,
        rows: Tensor,
        stuck: Tensor | None = None,
        deterministic: bool = False,
        stuck_time: int = 3,
        group: int = 1,
    ):
        self.bank, self.rows, self.deterministic, self.stuck_time, self.group = (
            bank,
            rows,
            deterministic,
            stuck_time,
            group,
        )
        if group > 1:
            blocks = rows.view(-1, group)
            assert bool((blocks == blocks[:, :1]).all()), "rows must come in blocks of one agent"
            self.block_ids = blocks[:, 0]
        self.stuck = torch.zeros(len(rows), dtype=torch.bool, device=rows.device) if stuck is None else stuck

    def reset(self, n: int) -> None:
        assert n == len(self.rows), f"batch {n} vs {len(self.rows)} rows"
        self.past_poses: list[Tensor] = []
        self.past_actions: list[Tensor] = []

    def probs(self, x: Tensor, s: State, seat: int) -> Tensor:
        """The distribution actions are sampled from [B, N_ACTIONS]."""
        with torch.no_grad():
            if self.group > 1:
                logits = self.bank.logits(x.view(-1, self.group, x.shape[-1]), self.block_ids).reshape(x.shape[0], -1)
            else:
                logits = self.bank.logits(x[:, None], self.rows)[:, 0]
            p = torch.softmax(logits, -1)
        if self.stuck.any() and len(self.past_poses) >= self.stuck_time:
            pose = torch.cat([s.pos[:, seat], s.ori[:, seat, None]], -1)
            still = (
                torch.stack([(h == pose).all(-1) for h in self.past_poses[-self.stuck_time :]], 0).all(0) & self.stuck
            )
            if still.any():
                tried = torch.zeros_like(p, dtype=torch.bool)
                for a in self.past_actions[-self.stuck_time :]:
                    tried.scatter_(1, a[:, None], True)
                p = torch.where(still[:, None], remove_and_renormalize(p, tried), p)
        self._pose = torch.cat([s.pos[:, seat], s.ori[:, seat, None]], -1)
        return p

    def act(self, x: Tensor, s: State, seat: int, generator: torch.Generator | None = None) -> Tensor:
        p = self.probs(x, s, seat)
        return p.argmax(-1) if self.deterministic else torch.multinomial(p, 1, generator=generator)[:, 0]

    def observe(self, own_action: Tensor, partner_action: Tensor, s: State) -> None:
        self.past_poses.append(self._pose)
        self.past_actions.append(own_action)
        if len(self.past_poses) > self.stuck_time:
            self.past_poses.pop(0)
            self.past_actions.pop(0)


def train_bc(
    observations: Sequence[Tensor],
    actions: Sequence[Tensor],
    seeds: Sequence[int],
    device: torch.device | str,
    steps: int = 6000,
    batch: int = 64,
    lr: float = 1e-3,
    val_frac: float = 0.15,
    eval_every: int = 100,
    weight_decay: float = 0.0,
    epochs: int | None = None,
    select: str = "val",
) -> tuple[PolicyBank, dict[str, Tensor]]:
    """Fit one BC policy per entry on its own pairs (observations[i] [n_i, N_FEATURES], actions[i] [n_i]).

    A random val_frac of each policy's pairs is held out. With select="val" the weights at the lowest
    validation cross-entropy are kept. With `epochs` (the human_aware_rl schedule) training runs for that
    many passes over the largest training set, the learning rate drops tenfold for the last quarter, and
    the final weights are kept.
    """
    if epochs is not None:
        n_max = max(int(round((1 - val_frac) * len(a))) for a in actions)
        steps, select = int(math.ceil(epochs * n_max / batch)), "last"
    N = len(observations)
    bank = PolicyBank(N, seeds=seeds, critic=False).to(device)
    g = torch.Generator().manual_seed(int(seeds[0]) + 12345)
    train, val = [], []
    for o, a in zip(observations, actions):
        perm = torch.randperm(len(o), generator=g)
        nv = max(1, int(round(val_frac * len(o))))
        val.append((o[perm[:nv]].to(device), a[perm[:nv]].to(device)))
        train.append((o[perm[nv:]].to(device), a[perm[nv:]].to(device)))
    opt = torch.optim.Adam(bank.parameters(), lr=lr, weight_decay=weight_decay)
    ids = torch.arange(N, device=device)
    best = torch.full((N,), float("inf"), device=device)
    best_state = {k: v.detach().clone() for k, v in bank.state_dict().items()}
    best_step = torch.zeros(N, dtype=torch.long)

    nv_max = max(len(a) for _, a in val)
    val_obs = torch.zeros(N, nv_max, N_FEATURES, device=device)
    val_act = torch.zeros(N, nv_max, dtype=torch.long, device=device)
    val_mask = torch.zeros(N, nv_max, device=device)
    for i, (o, a) in enumerate(val):
        val_obs[i, : len(a)], val_act[i, : len(a)], val_mask[i, : len(a)] = o, a, 1
    train_obs = torch.cat([o for o, _ in train])
    train_act = torch.cat([a for _, a in train])
    count = torch.tensor([len(a) for _, a in train], device=device)
    offset = torch.cumsum(count, 0) - count

    gd = torch.Generator(device=device).manual_seed(int(seeds[0]) + 777)
    sched = (
        torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(0.75 * steps)], gamma=0.1)
        if select == "last"
        else None
    )
    for step in range(steps):
        j = offset[:, None] + (torch.rand(N, batch, generator=gd, device=device) * count[:, None]).long()
        j = torch.minimum(j, (offset + count - 1)[:, None])
        logits = bank.logits(train_obs[j], ids)
        loss = (
            F.cross_entropy(logits.reshape(-1, N_ACTIONS), train_act[j].reshape(-1), reduction="none")
            .view(N, batch)
            .mean(1)
            .sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if (step + 1) % eval_every == 0 or step == steps - 1:
            with torch.no_grad():
                ce = F.cross_entropy(
                    bank.logits(val_obs, ids).reshape(-1, N_ACTIONS), val_act.reshape(-1), reduction="none"
                )
                v = (ce.view(N, nv_max) * val_mask).sum(1) / val_mask.sum(1)
                better = (v < best) if select == "val" else torch.ones_like(best, dtype=torch.bool)
                if better.any():
                    best = torch.where(better, v, best)
                    best_step[better.cpu()] = step + 1
                    for k, p in bank.state_dict().items():
                        if k != "scale":
                            best_state[k][better] = p[better].detach().clone()
    bank.load_state_dict(best_state)
    logger.debug(
        f"BC: {N} models, best validation CE median {float(best.median()):.3f}, "
        f"best step median {int(best_step.median())} of {steps}"
    )
    return bank, {"val_ce": best.cpu(), "best_step": best_step}


def play_pairs(
    layout: str,
    bank: PolicyBank,
    stuck: Tensor,
    rows_a: Sequence[int] | Tensor,
    rows_b: Sequence[int] | Tensor,
    n_games: int,
    device: torch.device | str,
    record: bool = False,
    generator: torch.Generator | None = None,
    chunk: int = 16384,
    horizon: int = 400,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Agent rows_a[p] at seat 0 with agent rows_b[p] at seat 1, n_games games per pair.

    Returns the scores [n_pairs, n_games] and, if record, seat 0's records on the CPU: feat
    [n_pairs, n_games, T, N_FEATURES] (half), action and partner [n_pairs, n_games, T] (uint8).
    """
    env = Overcooked(layout, device, horizon=horizon)
    rows_a, rows_b = torch.as_tensor(rows_a, device=device), torch.as_tensor(rows_b, device=device)
    n_pairs = len(rows_a)
    seat0, seat1 = rows_a.repeat_interleave(n_games), rows_b.repeat_interleave(n_games)
    chunk = max(n_games, chunk // n_games * n_games)  # whole pairs per chunk, so that rows come in blocks
    scores, records = [], []
    for c0 in range(0, len(seat0), chunk):
        a, b = seat0[c0 : c0 + chunk], seat1[c0 : c0 + chunk]
        players = (BankPolicy(bank, a, stuck[a], group=n_games), BankPolicy(bank, b, stuck[b], group=n_games))
        with torch.no_grad():
            out = rollout(env, players, len(a), generator=generator, record=record, horizon=horizon, seat0_half=True)
        if record:
            score, r = out
            records.append(
                {
                    "feat": r["feat"].cpu(),
                    "action": r["action"][:, :, 0].to(torch.uint8).cpu(),
                    "partner": r["action"][:, :, 1].to(torch.uint8).cpu(),
                }
            )
        else:
            score = out
        scores.append(score)
    scores = torch.cat(scores).view(n_pairs, n_games).cpu()
    if record:
        return scores, {
            k: torch.cat([r[k] for r in records]).view(n_pairs, n_games, *records[0][k].shape[1:]) for k in records[0]
        }
    return scores


@dataclass(frozen=True)
class PPOConfig:
    games: int = 64  # self-play games per agent and iteration
    lr: float = 5e-4
    epochs: int = 4
    minibatches: int = 4
    clip: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    lam: float = 0.98
    reward_scale: float = 0.1


def gae(reward: Tensor, value: Tensor, gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """Generalized advantage estimation over the last axis (time); the value after the last step is 0."""
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(reward[..., 0])
    T = reward.shape[-1]
    for t in reversed(range(T)):
        next_value = value[..., t + 1] if t < T - 1 else torch.zeros_like(last)
        delta = reward[..., t] + gamma * next_value - value[..., t]
        last = delta + gamma * lam * last
        adv[..., t] = last
    return adv, adv + value


def train_ppo_selfplay(
    layout: str,
    specs: Sequence[dict],
    device: torch.device | str,
    iters: int,
    config: PPOConfig = PPOConfig(),
    seed: int = 0,
    checkpoint_every: int = 25,
    on_checkpoint: Callable[[int, PolicyBank, np.ndarray], None] | None = None,
) -> tuple[PolicyBank, np.ndarray]:
    """Train len(specs) agents by self-play on one layout, all in one bank.

    specs[i] = {"seed", "ent", "shape_iters"}: agent i's initialization seed, entropy coefficient, and the
    iterations over which its shaping coefficient falls from 1 to 0. Every iteration each agent plays
    config.games games of 400 steps. Every checkpoint_every iterations on_checkpoint(iteration, bank,
    curve) is called. Returns the bank and the curve [iters, N] of soups reward per game (unshaped).
    """
    c = config
    N, E = len(specs), c.games
    env = Overcooked(layout, device)
    T = env.horizon
    bank = PolicyBank(N, seeds=[sp["seed"] for sp in specs]).to(device)
    opt = torch.optim.Adam(bank.parameters(), lr=c.lr, eps=1e-5)
    torch.manual_seed(seed)  # minibatch permutations
    gen = torch.Generator(device=device).manual_seed(seed)
    ent = torch.tensor([float(sp["ent"]) for sp in specs], device=device)
    shape_iters = torch.tensor([float(sp["shape_iters"]) for sp in specs], device=device)
    ids = torch.arange(N, device=device)
    curve = np.zeros((iters, N))
    t_start = time.time()
    for it in range(iters):
        coef = (1.0 - it / shape_iters).clamp(min=0.0)
        s = env.reset(N * E)
        obs, act, logp, val, rew = [], [], [], [], []
        score = torch.zeros(N * E, device=device)
        with torch.no_grad():
            for _ in range(T):
                x = env.features(s).view(N, E * 2, N_FEATURES)  # rows: game-major, seat-minor
                logits, v = bank.logits(x, ids), bank.value(x, ids)
                a = torch.multinomial(torch.softmax(logits.reshape(-1, N_ACTIONS), -1), 1, generator=gen)
                a = a[:, 0].view(N, E * 2)
                lp = torch.log_softmax(logits, -1).gather(-1, a[..., None])[..., 0]
                r, shaped = env.step(s, a.view(N * E, 2))
                score += r
                obs.append(x)
                act.append(a)
                logp.append(lp)
                val.append(v)
                rew.append((r[:, None] + coef.repeat_interleave(E)[:, None] * shaped).view(N, E * 2))
        obs, act, logp, val, rew = (torch.stack(z, 2) for z in (obs, act, logp, val, rew))  # [N, 2E, T, ...]
        adv, ret = gae(rew * c.reward_scale, val, c.gamma, c.lam)
        obs, act, logp, adv, ret = (z.flatten(1, 2) for z in (obs, act, logp, adv, ret))
        adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
        L = obs.shape[1]
        clipped = []
        for _ in range(c.epochs):
            perm = torch.randperm(L, device=device)
            for mb in perm.split(L // c.minibatches):
                logits, v = bank.logits(obs[:, mb], ids), bank.value(obs[:, mb], ids)
                log_probs = torch.log_softmax(logits, -1)
                ratio = (log_probs.gather(-1, act[:, mb, None])[..., 0] - logp[:, mb]).exp()
                a_ = adv[:, mb]
                policy_loss = -torch.min(ratio * a_, ratio.clamp(1 - c.clip, 1 + c.clip) * a_).mean(1)
                value_loss = 0.5 * ((v - ret[:, mb]) ** 2).mean(1)
                entropy = -(log_probs.exp() * log_probs).sum(-1).mean(1)
                loss = (policy_loss + c.value_coef * value_loss - ent * entropy).sum()
                opt.zero_grad()
                loss.backward()
                with torch.no_grad():  # clip each agent's gradient norm separately
                    sq = sum(p.grad.pow(2).flatten(1).sum(1) for p in bank.parameters() if p.grad is not None)
                    scale = (c.max_grad_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
                    for p in bank.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale.view(-1, *[1] * (p.grad.dim() - 1)))
                opt.step()
                clipped.append(float(((ratio - 1).abs() > c.clip).float().mean()))
        curve[it] = score.view(N, E).mean(1).cpu().numpy()
        if it % 10 == 0 or it == iters - 1:
            logger.info(
                f"{layout} PPO it {it + 1}/{iters}: soups reward per game mean {curve[it].mean():.1f} "
                f"(max {curve[it].max():.1f}, min {curve[it].min():.1f}), clip {np.mean(clipped):.3f}, "
                f"{time.time() - t_start:.0f}s"
            )
        if on_checkpoint is not None and ((it + 1) % checkpoint_every == 0 or it == iters - 1):
            on_checkpoint(it + 1, bank, curve[: it + 1])
    return bank, curve
