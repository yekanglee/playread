"""Batched PPO (Schulman et al. 2017) for many small hill-game agents at once.

An agent is a Gaussian policy over the force with a tanh-squashed mean and a state-independent log std,
plus a separate value network, both MLPs with two tanh hidden layers. Its observation is the game state
followed by the opponent's last action; agents without history see that part zeroed.

All agents live in one `AgentBank` as stacked weights [n_agents, in, out], and every forward pass takes
the agent of each row. Losses are summed over agents, gradients are clipped per agent and Adam is
elementwise, so training n agents together is n independent PPO runs.

An agent always plays seat a, the seat a test strategy takes in records and ground truth. The reward of a
step is its step score (+1 when nearer the hill than the opponent after the step, -1 otherwise), read from
the next state the policy is shown; the last step's reward follows from the match margin.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from playread.games.hill import ACTION_DIM, HELDOUT_CONDITIONS, STATE_FEATURES, TRAIN_CONDITIONS, make_env
from playread.strategies.hill import ARCHETYPES, ScriptedPolicy

logger = logging.getLogger(__name__)

STATE_DIM = len(STATE_FEATURES)
OBS_DIM = STATE_DIM + ACTION_DIM
LOG_STD_MIN, LOG_STD_MAX = -3.0, 0.5
_OPP_HILL, _OWN_HILL = STATE_FEATURES.index("opp_hill_dist"), STATE_FEATURES.index("my_hill_dist")


class AgentBank(nn.Module):
    """n independent agents with stacked weights.

    Args:
        n_agents: number of agents.
        hidden: width of the hidden layers.
        history: per agent, 1 if it sees the opponent's last action (stored as the buffer `hist`).
        seeds: per agent, the seed of its orthogonal initialization.
        log_std_init: initial log std of every action component.
    """

    def __init__(
        self,
        n_agents: int,
        hidden: int = 64,
        history: Sequence[int] | Tensor | None = None,
        seeds: Sequence[int] | None = None,
        log_std_init: float = -0.5,
    ):
        super().__init__()
        self.n_agents, self.hidden = n_agents, hidden
        seeds = list(range(n_agents)) if seeds is None else list(seeds)
        history = torch.zeros(n_agents) if history is None else torch.as_tensor(history, dtype=torch.float32)
        self.register_buffer("hist", history.clone())
        layers = {
            "a": [(OBS_DIM, hidden, math.sqrt(2)), (hidden, hidden, math.sqrt(2)), (hidden, ACTION_DIM, 0.01)],
            "c": [(OBS_DIM, hidden, math.sqrt(2)), (hidden, hidden, math.sqrt(2)), (hidden, 1, 1.0)],
        }
        for net, shapes in layers.items():
            for layer, (d_in, d_out, gain) in enumerate(shapes, 1):
                W = torch.empty(n_agents, d_in, d_out)
                for k in range(n_agents):
                    g = torch.Generator().manual_seed(int(seeds[k]) * 101 + (0 if net == "a" else 50) + layer)
                    w = torch.empty(d_out, d_in)
                    nn.init.orthogonal_(w, gain=gain, generator=g)
                    W[k] = w.T
                setattr(self, f"{net}W{layer}", nn.Parameter(W))
                setattr(self, f"{net}b{layer}", nn.Parameter(torch.zeros(n_agents, d_out)))
        self.log_std = nn.Parameter(torch.full((n_agents, ACTION_DIM), float(log_std_init)))

    def _forward(self, x: Tensor, net: str, ids: Tensor) -> Tensor:
        """x [n, L, OBS_DIM] for the agents ids [n] -> [n, L, out]."""
        x = torch.cat([x[..., :STATE_DIM], x[..., STATE_DIM:] * self.hist[ids].view(-1, 1, 1)], -1)
        for layer in (1, 2, 3):
            weight, bias = self.get_parameter(f"{net}W{layer}")[ids], self.get_parameter(f"{net}b{layer}")[ids]
            x = torch.baddbmm(bias.unsqueeze(1), x, weight)
            if layer < 3:
                x = torch.tanh(x)
        return x

    def actor(self, x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
        """Mean [n, L, 2] and std [n, 1, 2] of the action distribution."""
        std = self.log_std[ids].clamp(LOG_STD_MIN, LOG_STD_MAX).exp().unsqueeze(1)
        return torch.tanh(self._forward(x, "a", ids)), std

    def critic(self, x: Tensor, ids: Tensor) -> Tensor:
        return self._forward(x, "c", ids)[..., 0]

    def agent_state(self, i: int) -> dict[str, Tensor]:
        """The weights of agent i alone, on the CPU."""
        return {k: v[i].detach().clone().cpu() for k, v in self.state_dict().items()}

    @classmethod
    def from_agent_states(cls, states: Sequence[dict[str, Tensor]], hidden: int = 64) -> AgentBank:
        bank = cls(len(states), hidden=hidden)
        bank.load_state_dict({k: torch.stack([s[k] for s in states]) for k in states[0]})
        return bank


def _gaussian_log_prob(a: Tensor, mu: Tensor, std: Tensor) -> Tensor:
    return (-0.5 * ((a - mu) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)


class AgentPolicy:
    """Agents of a bank as a batched hill policy: row b is agent ids[b]. Samples actions unless
    deterministic."""

    def __init__(self, bank: AgentBank, ids: Tensor, deterministic: bool = False):
        self.bank, self.ids, self.deterministic = bank, ids, deterministic

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size != len(self.ids):
            raise ValueError(f"batch of {batch_size} for {len(self.ids)} agent rows")
        self.prev_opp = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.seat = None

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        self.seat = seat
        obs = torch.cat([s, self.prev_opp], -1)[:, None]  # every row a group of one
        with torch.no_grad():
            mu, std = self.bank.actor(obs, self.ids)
        a = mu if self.deterministic else mu + std * torch.randn_like(mu)
        return a[:, 0]

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        self.prev_opp = (action_b if self.seat == 0 else action_a).clone()


class _RolloutPlayer:
    """n agents x E matches, rows agent-major (row b is agent ids[b // E]). With `collect`, keeps the
    observations, actions, log probabilities, values and rewards PPO needs."""

    def __init__(self, bank: AgentBank, ids: Tensor, n_matches: int, collect: bool = False):
        self.bank, self.ids, self.E, self.collect = bank, ids, n_matches, collect
        self.n = len(ids)

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        assert batch_size == self.n * self.E
        self.prev_opp = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.seat = None
        self.buffer = dict(obs=[], action=[], log_prob=[], value=[], reward=[])

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        self.seat = seat
        buf = self.buffer
        if self.collect and buf["obs"]:  # the step score of the previous step
            buf["reward"].append(2.0 * ((s[:, _OPP_HILL] - s[:, _OWN_HILL]) > 0).float() - 1.0)
        obs = torch.cat([s, self.prev_opp], -1).view(self.n, self.E, OBS_DIM)
        mu, std = self.bank.actor(obs, self.ids)
        a = mu + std * torch.randn_like(mu)
        if self.collect:
            buf["obs"].append(obs)
            buf["action"].append(a)
            buf["log_prob"].append(_gaussian_log_prob(a, mu, std))
            buf["value"].append(self.bank.critic(obs, self.ids))
        return a.reshape(-1, ACTION_DIM)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        self.prev_opp = (action_b if self.seat == 0 else action_a).clone()


class MixedOpponent:
    """Scripted opponents, with the rows in `mask` taken over by a neural policy (self-play)."""

    def __init__(self, scripted, neural=None, mask: Tensor | None = None):
        self.scripted, self.neural, self.mask = scripted, neural, mask

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        self.scripted.reset(batch_size, device)
        if self.neural is not None:
            self.neural.reset(batch_size, device)

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        a = self.scripted(s, seat)
        if self.neural is not None:
            a = torch.where(self.mask[:, None], self.neural(s, seat), a)
        return a

    def observe(self, *args) -> None:
        self.scripted.observe(*args)
        if self.neural is not None:
            self.neural.observe(*args)


class StationaryPolicy:
    """Applies no force."""

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        return torch.zeros(s.shape[0], ACTION_DIM, device=s.device)

    def observe(self, *args) -> None:
        pass


class RandomPolicy:
    """A uniform random force in [-1, 1]^2 at every step."""

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        return torch.rand(s.shape[0], ACTION_DIM, device=s.device) * 2 - 1

    def observe(self, *args) -> None:
        pass


class Rollout(NamedTuple):
    """Matches of n agents x E: obs [n, E, T, OBS_DIM], action [n, E, T, 2], log_prob, value and reward
    [n, E, T], margin [n, E]."""

    obs: Tensor
    action: Tensor
    log_prob: Tensor
    value: Tensor
    reward: Tensor
    margin: Tensor


def rollout(
    bank: AgentBank,
    ids: Tensor,
    n_matches: int,
    condition: int,
    opponents: Sequence[dict],
    self_play: Tensor,
    snapshot: AgentBank | None,
    device: torch.device | str,
) -> Rollout:
    """n_matches matches per agent in ids under one condition, against scripted opponents (one parameter
    dict per row) except on the rows of `self_play`, where the same agents of `snapshot` play."""
    n = len(ids)
    batch = n * n_matches
    env = make_env(condition, device=device)
    player = _RolloutPlayer(bank, ids, n_matches, collect=True)
    neural = _RolloutPlayer(snapshot, ids, n_matches) if snapshot is not None and bool(self_play.any()) else None
    opponent = MixedOpponent(ScriptedPolicy(opponents, device), neural, self_play)
    with torch.no_grad():
        margin = env.match(player, opponent, batch, hard=True)
    buf = player.buffer
    reward = torch.stack(buf["reward"], 1)  # [batch, T - 1]
    last = torch.round(margin * env.horizon - reward.sum(1))
    assert bool(((last == 1) | (last == -1)).all()), "step rewards do not add up to the margin"
    reward = torch.cat([reward, last[:, None]], 1).view(n, n_matches, env.horizon)

    def steps(key: str) -> Tensor:
        return torch.stack(buf[key], 2)

    return Rollout(steps("obs"), steps("action"), steps("log_prob"), steps("value"), reward, margin.view(n, n_matches))


def gae(reward: Tensor, value: Tensor, gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """Generalized advantage estimates (Schulman et al. 2016) and returns over the last axis."""
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(reward[..., 0])
    T = reward.shape[-1]
    for t in reversed(range(T)):
        next_value = value[..., t + 1] if t < T - 1 else torch.zeros_like(last)
        delta = reward[..., t] + gamma * next_value - value[..., t]
        last = delta + gamma * lam * last
        adv[..., t] = last
    return adv, adv + value


@dataclass
class PPOConfig:
    n_matches: int = 64  # matches per agent and iteration
    lr: float = 3e-4
    epochs: int = 4
    n_minibatches: int = 4
    clip: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    lam: float = 0.95
    reward_scale: float = 0.1
    snapshot_every: int = 10  # iterations between self-play snapshots
    league_size: int = 5  # snapshots kept


def ppo_update(
    bank: AgentBank,
    optimizer: torch.optim.Optimizer,
    ids: Tensor,
    obs: Tensor,
    action: Tensor,
    log_prob_old: Tensor,
    adv: Tensor,
    returns: Tensor,
    entropy_coef: Tensor,
    config: PPOConfig,
) -> float:
    """PPO epochs on the steps of agents ids (obs [n, L, OBS_DIM], the rest [n, L]). Returns the mean
    fraction of clipped ratios."""
    L = obs.shape[1]
    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    clipped = []
    for _ in range(config.epochs):
        perm = torch.randperm(L, device=obs.device)
        for mb in perm.split(L // config.n_minibatches):
            mu, std = bank.actor(obs[:, mb], ids)
            v = bank.critic(obs[:, mb], ids)
            ratio = (_gaussian_log_prob(action[:, mb], mu, std) - log_prob_old[:, mb]).exp()
            a = adv[:, mb]
            pg = -torch.min(ratio * a, ratio.clamp(1 - config.clip, 1 + config.clip) * a).mean(1)
            vf = 0.5 * ((v - returns[:, mb]) ** 2).mean(1)
            entropy = (0.5 + 0.5 * math.log(2 * math.pi) + torch.log(std)).sum(-1).mean(1)
            loss = (pg + config.value_coef * vf - entropy_coef * entropy).sum()
            optimizer.zero_grad()
            loss.backward()
            with torch.no_grad():  # clip each agent's gradient on its own
                sq = sum(p.grad.pow(2).flatten(1).sum(1) for p in bank.parameters() if p.grad is not None)
                scale = (config.max_grad_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
                for p in bank.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale.view(-1, *[1] * (p.grad.dim() - 1)))
            optimizer.step()
            with torch.no_grad():
                clipped.append(float(((ratio - 1).abs() > config.clip).float().mean()))
    return float(np.mean(clipped))


# Played on self-play rows, where its actions are replaced; any parameters give the same matches.
_SELF_PLAY_FILLER = ARCHETYPES["camper"]


@dataclass
class TrainingSpec:
    """What one agent trains against.

    Args:
        opponents: scripted parameter dicts, one drawn per match.
        conditions: conditions, one drawn per iteration.
        iterations: PPO iterations; the agent's weights are kept at the last one.
        self_play: share of matches against a snapshot of the agent itself.
        entropy: entropy bonus.
    """

    opponents: list[dict]
    conditions: list[int]
    iterations: int
    self_play: float = 0.0
    entropy: float = 0.0

    def __post_init__(self):
        if not self.opponents and self.self_play < 1.0:
            raise ValueError("an agent without scripted opponents must play only itself")


def train_agents(
    bank: AgentBank,
    specs: Sequence[TrainingSpec],
    config: PPOConfig | None = None,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
    allowed_conditions: Sequence[int] = TRAIN_CONDITIONS,
    log: Callable[[str], None] = logger.info,
) -> tuple[list[dict[str, Tensor]], dict]:
    """Train agent i of the bank on specs[i] with PPO, all agents at once.

    Every iteration each active agent draws a condition and plays config.n_matches matches; self-play
    rows face a snapshot drawn from a league of recent copies of the bank. Returns the weights of every
    agent at its last iteration and a log: curve [iterations, n] (mean training margin), conditions
    [iterations, n] (-1 once an agent stops) and the config.
    """
    config = config or PPOConfig()
    E = config.n_matches
    for sp in specs:
        if not set(sp.conditions) <= set(allowed_conditions) or set(sp.conditions) & set(HELDOUT_CONDITIONS):
            raise ValueError("an agent trains outside the allowed conditions")
    n = len(specs)
    bank.to(device)
    optimizer = torch.optim.Adam(bank.parameters(), lr=config.lr, eps=1e-5)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    entropy = torch.tensor([float(sp.entropy) for sp in specs], device=device)
    max_it = max(sp.iterations for sp in specs)
    league = [copy.deepcopy(bank).requires_grad_(False)]
    finals: list[dict[str, Tensor] | None] = [None] * n
    curve = np.full((max_it, n), np.nan)
    played = np.full((max_it, n), -1)
    for it in range(max_it):
        active = [i for i in range(n) if it < specs[i].iterations]
        condition = {i: int(specs[i].conditions[rng.integers(len(specs[i].conditions))]) for i in active}
        snapshot = league[rng.integers(len(league))]
        steps = {}
        for c in sorted(set(condition.values())):
            group = [i for i in active if condition[i] == c]
            opponents, mask = [], []
            for i in group:
                sp = specs[i]
                n_self = int(round(sp.self_play * E))
                for r in range(E):
                    if r < n_self:
                        opponents.append(_SELF_PLAY_FILLER)
                        mask.append(True)
                    else:
                        opponents.append(sp.opponents[rng.integers(len(sp.opponents))])
                        mask.append(False)
            ids = torch.tensor(group, device=device)
            out = rollout(bank, ids, E, c, opponents, torch.tensor(mask, device=device), snapshot, device)
            for j, i in enumerate(group):
                steps[i] = [x[j] for x in out]
                own = mask[j * E : (j + 1) * E]
                margins = out.margin[j]
                curve[it, i] = float(margins.mean() if all(own) else margins[~torch.tensor(own, device=device)].mean())
                played[it, i] = c
        ids = torch.tensor(active, device=device)
        obs, action, log_prob, value, reward, _ = (torch.stack([steps[i][k] for i in active]) for k in range(6))
        adv, returns = gae(reward * config.reward_scale, value, config.gamma, config.lam)

        def flat(x: Tensor) -> Tensor:
            return x.flatten(1, 2)

        clip_fraction = ppo_update(
            bank, optimizer, ids, flat(obs), flat(action), flat(log_prob), flat(adv), flat(returns), entropy[ids],
            config,
        )  # fmt: skip
        for i in active:
            if it + 1 == specs[i].iterations:
                finals[i] = bank.agent_state(i)
        if (it + 1) % config.snapshot_every == 0:
            league.append(copy.deepcopy(bank).requires_grad_(False))
            league = league[-config.league_size :]
        if it % 10 == 0 or it == max_it - 1:
            std = float(bank.log_std[ids].clamp(LOG_STD_MIN, LOG_STD_MAX).exp().mean())
            log(
                f"PPO iteration {it + 1}/{max_it}: {len(active)} active agents, mean training margin "
                f"{np.nanmean(curve[it]):+.3f}, clip fraction {clip_fraction:.3f}, mean std {std:.3f}"
            )
    return finals, dict(curve=curve, conditions=played, config=asdict(config))
