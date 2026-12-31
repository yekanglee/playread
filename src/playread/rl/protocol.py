"""The record, target and ground-truth protocol of `playread.data.hill` for any batched policy, and a
population that mixes scripted strategies with trained agents.

Each function takes `make_policy(rows)`, returning a policy that plays strategies `rows` (indices in
0..n-1) as batch rows, and reproduces its counterpart in `playread.data.hill` exactly when that policy
is the scripted one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from playread.data.hill import Record
from playread.games.hill import ACTION_DIM, STATE_FEATURES, TRAIN_CONDITIONS, HillPolicy, make_env
from playread.rl.ppo import AgentBank, AgentPolicy
from playread.strategies.hill import PROBE_NAMES, PROBES, ScriptedPolicy

MakePolicy = Callable[[list[int]], HillPolicy]


def _record(n: int, episodes: int, horizon: int) -> Record:
    return dict(
        state=torch.zeros(n, episodes, horizon, len(STATE_FEATURES)),
        action=torch.zeros(n, episodes, horizon, ACTION_DIM),
        opp_action=torch.zeros(n, episodes, horizon, ACTION_DIM),
    )


def probe_records(
    make_policy: MakePolicy,
    n: int,
    episodes_per_probe: int = 3,
    conditions: Sequence[int] = TRAIN_CONDITIONS,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
    chunk: int = 256,
) -> Record:
    """`data.hill.record_probes_cross` for n strategies of any policy: episode k against probe p is
    played under conditions[(p + k) % len(conditions)]."""
    horizon = make_env(0).horizon
    R = len(PROBE_NAMES) * episodes_per_probe
    out = _record(n, R, horizon)
    out["margin"] = torch.zeros(n, R)
    out["probe"] = torch.tensor([p for p in range(len(PROBE_NAMES)) for _ in range(episodes_per_probe)])
    out["condition"] = torch.zeros(n, R, dtype=torch.long)
    generator = torch.Generator(device=device).manual_seed(seed)
    for r in range(R):
        probe = int(out["probe"][r])
        condition = conditions[(probe + r % episodes_per_probe) % len(conditions)]
        env = make_env(condition, device=device)
        for c0 in range(0, n, chunk):
            rows = list(range(c0, min(n, c0 + chunk)))
            B = len(rows)
            opponent = ScriptedPolicy([PROBES[PROBE_NAMES[probe]]] * B, device)
            with torch.no_grad():
                margin, trace = env.match(make_policy(rows), opponent, B, hard=True, generator=generator, record=True)
            out["state"][c0 : c0 + B, r] = trace["state"][0].cpu()
            out["action"][c0 : c0 + B, r] = trace["action"][0].cpu()
            out["opp_action"][c0 : c0 + B, r] = trace["action"][1].cpu()
            out["margin"][c0 : c0 + B, r] = margin.cpu()
        out["condition"][:, r] = condition
    return out


def target_episodes(
    make_policy: MakePolicy,
    n: int,
    opponents: Sequence[dict],
    n_rounds: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    chunk: int = 2048,
) -> Record:
    """`data.hill.record_targets` for any policy: in each round, every strategy against a random scripted
    opponent (parameter dicts) under a random training condition."""
    horizon = make_env(0).horizon
    rng = np.random.default_rng(seed)
    out = _record(n, n_rounds, horizon)
    played = []
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    for r in range(n_rounds):
        condition = int(rng.choice(TRAIN_CONDITIONS))
        played.append(condition)
        env = make_env(condition, device=device)
        opp = rng.choice(len(opponents), size=n)
        for c0 in range(0, n, chunk):
            rows = list(range(c0, min(n, c0 + chunk)))
            B = len(rows)
            opponent = ScriptedPolicy([opponents[j] for j in opp[c0 : c0 + B]], device)
            with torch.no_grad():
                _, trace = env.match(make_policy(rows), opponent, B, hard=True, generator=generator, record=True)
            out["state"][c0 : c0 + B, r] = trace["state"][0].cpu()
            out["action"][c0 : c0 + B, r] = trace["action"][0].cpu()
            out["opp_action"][c0 : c0 + B, r] = trace["action"][1].cpu()
    out["condition"] = torch.tensor(played, dtype=torch.long).repeat(n, 1)
    return out


def matchup_table(
    make_policy: MakePolicy,
    n: int,
    opponents: Sequence[dict],
    condition: int,
    n_starts: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    chunk: int = 2048,
) -> Tensor:
    """`data.hill.matchups` with any policy in seat a against scripted opponents (parameter dicts) in
    seat b: mean margins [n, len(opponents)] over n_starts random starts."""
    env = make_env(condition, device=device)
    pairs = [(i, j) for i in range(n) for j in range(len(opponents))]
    out = torch.zeros(len(pairs))
    generator = torch.Generator(device=device).manual_seed(seed)
    for c0 in range(0, len(pairs), chunk):
        sel = pairs[c0 : c0 + chunk]
        B = len(sel)
        policy = make_policy([i for i, _ in sel] * n_starts)
        opponent = ScriptedPolicy([opponents[j] for _, j in sel] * n_starts, device)
        with torch.no_grad():
            margin = env.match(policy, opponent, B * n_starts, hard=True, generator=generator)
        out[c0 : c0 + B] = margin.view(n_starts, B).mean(0).cpu()
    return out.view(n, len(opponents))


class MixedPopulation:
    """Rows 0..len(params)-1 are scripted strategies with these parameters; row len(params) + i is
    agent i of the bank."""

    def __init__(self, params: Sequence[dict], bank: AgentBank, device: torch.device | str):
        self.params, self.bank, self.device = list(params), bank, device

    def policy(self, rows: Sequence[int]) -> MemberPolicy:
        return MemberPolicy(self, [int(r) for r in rows])


class MemberPolicy:
    """Batch row b plays population row rows[b], scripted or agent."""

    def __init__(self, population: MixedPopulation, rows: list[int]):
        n_scripted, device = len(population.params), population.device
        self.batch_size = len(rows)
        scripted = [b for b, r in enumerate(rows) if r < n_scripted]
        agents = [b for b, r in enumerate(rows) if r >= n_scripted]
        self.scripted = ScriptedPolicy([population.params[rows[b]] for b in scripted], device) if scripted else None
        self.agents = None
        if agents:
            ids = torch.tensor([rows[b] - n_scripted for b in agents], device=device)
            self.agents = AgentPolicy(population.bank, ids)
        self.scripted_rows = torch.tensor(scripted, device=device, dtype=torch.long)
        self.agent_rows = torch.tensor(agents, device=device, dtype=torch.long)

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size != self.batch_size:
            raise ValueError(f"batch of {batch_size} for {self.batch_size} rows")
        if self.scripted is not None:
            self.scripted.reset(len(self.scripted_rows), device)
        if self.agents is not None:
            self.agents.reset(len(self.agent_rows), device)

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        a = torch.zeros(s.shape[0], ACTION_DIM, device=s.device)
        if self.scripted is not None:
            a[self.scripted_rows] = self.scripted(s[self.scripted_rows], seat)
        if self.agents is not None:
            a[self.agent_rows] = self.agents(s[self.agent_rows], seat)
        return a

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        for policy, rows in ((self.scripted, self.scripted_rows), (self.agents, self.agent_rows)):
            if policy is not None:
                policy.observe(action_a[rows], action_b[rows], pos_a[rows], pos_b[rows])
