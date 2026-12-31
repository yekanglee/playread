"""Population, records and ground truth for king of the hill.

A record is what a reader sees of a strategy: episodes it played against the probe panel, each holding
the states it saw, the actions it took and the actions of its opponent. Ground truth is what a reader
must predict: the mean margin of a strategy against an opponent under a condition, obtained by playing
them from many random starts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from playread.games.hill import (
    ACTION_DIM,
    RULE_FEATURES,
    STANDARD_CONDITION,
    STATE_FEATURES,
    TRAIN_CONDITIONS,
    HillRules,
    make_env,
)
from playread.strategies.hill import PROBE_NAMES, PROBES, ScriptedPolicy, sample_population

Record = dict[str, Tensor]

# Strata of the published train/test split, in the order they were drawn. Static strategies are
# stratified by archetype, the other families as a whole.
_SPLIT_STRATA = ("adaptive", "camper", "orbiter", "pusher", "condition", "stochastic")


def stratum(strategy: dict) -> str:
    return strategy["archetype"] if strategy["family"] == "static" else strategy["family"]


def population(seed: int = 0, n_train: int = 500, n_test: int = 200) -> tuple[list[dict], list[int], list[int]]:
    """The 700-strategy population and its split, stratified by family.

    Returns (population, train indices, test indices).
    """
    pop = sample_population(seed=seed)
    rng = np.random.default_rng(seed + 1)
    strata = np.array([stratum(q) for q in pop])
    train, test = [], []
    for s in _SPLIT_STRATA:
        idx = np.flatnonzero(strata == s)
        rng.shuffle(idx)
        n_te = int(round(len(idx) * n_test / (n_train + n_test)))
        test += list(idx[:n_te])
        train += list(idx[n_te:])
    return pop, sorted(train), sorted(test)


def extra_population(n: int, seed: int) -> list[dict]:
    """An independent draw of about n strategies with the family proportions of the main population."""
    f = n / 700
    return sample_population(
        n_static=round(350 * f), n_condition=round(100 * f), n_adaptive=round(150 * f), n_stochastic=round(100 * f),
        seed=seed,
    )  # fmt: skip


def _state_dim(observe_rules: bool) -> int:
    return len(STATE_FEATURES) + (len(RULE_FEATURES) if observe_rules else 0)


def _empty_record(n: int, episodes: int, horizon: int, state_dim: int) -> Record:
    return dict(
        state=torch.zeros(n, episodes, horizon, state_dim),
        action=torch.zeros(n, episodes, horizon, ACTION_DIM),
        opp_action=torch.zeros(n, episodes, horizon, ACTION_DIM),
    )


def _play_into(out: Record, column, env, policy, opponent, batch, generator, rows) -> Tensor:
    with torch.no_grad():
        margin, trace = env.match(policy, opponent, batch, hard=True, generator=generator, record=True)
    out["state"][rows, column] = trace["state"][0].cpu()
    out["action"][rows, column] = trace["action"][0].cpu()
    out["opp_action"][rows, column] = trace["action"][1].cpu()
    return margin


def record_probes(
    pop: list[dict],
    idx: Sequence[int],
    condition: int,
    episodes_per_probe: int = 3,
    *,
    seed: int = 0,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    chunk: int = 256,
) -> Record:
    """Episodes of every strategy in idx against every probe under one condition.

    Returns state [n, R, T, F], action and opp_action [n, R, T, 2], margin [n, R], probe [R] and
    condition [n, R], with R = len(PROBES) * episodes_per_probe.
    """
    return _record_probe_panel(
        pop, idx, lambda probe, k: condition, episodes_per_probe, seed, rules, observe_rules, device, chunk
    )


def record_probes_cross(
    pop: list[dict],
    idx: Sequence[int],
    episodes_per_probe: int = 3,
    conditions: Sequence[int] = TRAIN_CONDITIONS,
    *,
    seed: int = 0,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    chunk: int = 256,
) -> Record:
    """Probe episodes spread over conditions: episode k against probe p is played under condition
    conditions[(p + k) % len(conditions)], so every probe is seen under several conditions and every
    condition with several probes. Same layout as `record_probes`."""
    return _record_probe_panel(
        pop, idx, lambda probe, k: conditions[(probe + k) % len(conditions)], episodes_per_probe, seed, rules,
        observe_rules, device, chunk,
    )  # fmt: skip


def _record_probe_panel(pop, idx, condition_of, m, seed, rules, observe_rules, device, chunk) -> Record:
    n, horizon = len(idx), make_env(0).horizon
    R = len(PROBE_NAMES) * m
    out = _empty_record(n, R, horizon, _state_dim(observe_rules))
    out["margin"] = torch.zeros(n, R)
    out["probe"] = torch.tensor([p for p in range(len(PROBE_NAMES)) for _ in range(m)])
    out["condition"] = torch.zeros(n, R, dtype=torch.long)
    generator = torch.Generator(device=device).manual_seed(seed)
    for r in range(R):
        probe = int(out["probe"][r])
        condition = condition_of(probe, r % m)
        env = make_env(condition, rules, observe_rules=observe_rules, device=device)
        for c0 in range(0, n, chunk):
            sel = idx[c0 : c0 + chunk]
            B = len(sel)
            policy = ScriptedPolicy([pop[i]["params"] for i in sel], device)
            opponent = ScriptedPolicy([PROBES[PROBE_NAMES[probe]]] * B, device)
            margin = _play_into(out, r, env, policy, opponent, B, generator, slice(c0, c0 + B))
            out["margin"][c0 : c0 + B, r] = margin.cpu()
        out["condition"][:, r] = condition
    return out


def record_targets(
    pop: list[dict],
    idx: Sequence[int],
    opponents: Sequence[int],
    n_rounds: int,
    *,
    seed: int,
    conditions: Sequence[int] | None = None,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    chunk: int = 2048,
) -> Record:
    """Training targets: every strategy in idx against a random opponent from `opponents` in each of
    `n_rounds` rounds, each round under a random training condition.

    `conditions` overrides the condition of each round; the opponents and starts are drawn as without it.
    Returns state [n, n_rounds, T, F], action and opp_action [n, n_rounds, T, 2] and condition [n, n_rounds].
    """
    n, horizon = len(idx), make_env(0).horizon
    rng = np.random.default_rng(seed)
    out = _empty_record(n, n_rounds, horizon, _state_dim(observe_rules))
    played = []
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    for r in range(n_rounds):
        condition = int(rng.choice(TRAIN_CONDITIONS))
        if conditions is not None:
            condition = conditions[r]
        played.append(condition)
        env = make_env(condition, rules, observe_rules=observe_rules, device=device)
        opp = rng.choice(opponents, size=n)
        for c0 in range(0, n, chunk):
            rows = slice(c0, c0 + chunk)
            B = len(idx[rows])
            policy = ScriptedPolicy([pop[i]["params"] for i in idx[rows]], device)
            opponent = ScriptedPolicy([pop[j]["params"] for j in opp[rows]], device)
            _play_into(out, r, env, policy, opponent, B, generator, rows)
    out["condition"] = torch.tensor(played, dtype=torch.long).repeat(n, 1)
    return out


def covering_conditions(n: int, opponents: Sequence[int], n_rounds: int, seed: int, cover: Sequence[int]) -> list[int]:
    """The round conditions `record_targets` draws, minimally changed so every condition in `cover`
    appears: a missing condition takes the last round of the most frequent one (ties: lowest index)."""
    rng = np.random.default_rng(seed)
    conditions = []
    for _ in range(n_rounds):  # replay record_targets' stream
        conditions.append(int(rng.choice(TRAIN_CONDITIONS)))
        rng.choice(opponents, size=n)
    if n_rounds < len(cover):
        raise ValueError("cannot cover every condition with fewer rounds than conditions")
    for c in cover:
        if c not in conditions:
            count = {k: conditions.count(k) for k in conditions}
            top = max(sorted(count), key=lambda k: count[k])
            conditions[max(j for j, k in enumerate(conditions) if k == top)] = c
    return conditions


def record_replays(
    pop: list[dict],
    idx: Sequence[int],
    rec: Record,
    *,
    seed: int,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    chunk: int = 2048,
) -> Record:
    """One fresh episode of every recorded match-up: the same probe under the same condition from a new
    start. Rows follow idx, which must be the rows of `rec`. Adds opp [n, R], the probe of each episode."""
    n, R = len(idx), rec["state"].shape[1]
    if rec["state"].shape[0] != n or not bool((rec["condition"] == rec["condition"][:1]).all()):
        raise ValueError("replays need one condition per episode index, shared by all rows")
    horizon = make_env(0).horizon
    out = _empty_record(n, R, horizon, _state_dim(observe_rules))
    generator = torch.Generator(device=device).manual_seed(seed + 2)
    for r in range(R):
        probe, condition = int(rec["probe"][r]), int(rec["condition"][0, r])
        env = make_env(condition, rules, observe_rules=observe_rules, device=device)
        for c0 in range(0, n, chunk):
            rows = slice(c0, c0 + chunk)
            B = len(idx[rows])
            policy = ScriptedPolicy([pop[i]["params"] for i in idx[rows]], device)
            opponent = ScriptedPolicy([PROBES[PROBE_NAMES[probe]]] * B, device)
            _play_into(out, r, env, policy, opponent, B, generator, rows)
    out["condition"] = rec["condition"].clone()
    out["opp"] = rec["probe"].repeat(n, 1)
    return out


def matchups(
    pop: list[dict],
    idx_a: Sequence[int],
    idx_b: Sequence[int],
    condition: int,
    n_starts: int = 8,
    *,
    seed: int = 0,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    chunk: int = 4096,
) -> Tensor:
    """Ground-truth margins [len(idx_a), len(idx_b)] under one condition, averaged over random starts."""
    env = make_env(condition, rules, observe_rules=observe_rules, device=device)
    pairs = [(i, j) for i in idx_a for j in idx_b]
    out = torch.zeros(len(pairs))
    generator = torch.Generator(device=device).manual_seed(seed)
    for c0 in range(0, len(pairs), chunk):
        sel = pairs[c0 : c0 + chunk]
        B = len(sel)
        policy_a = ScriptedPolicy([pop[i]["params"] for i, _ in sel] * n_starts, device)
        policy_b = ScriptedPolicy([pop[j]["params"] for _, j in sel] * n_starts, device)
        with torch.no_grad():
            margin = env.match(policy_a, policy_b, B * n_starts, hard=True, generator=generator)
        out[c0 : c0 + B] = margin.view(n_starts, B).mean(0).cpu()
    return out.view(len(idx_a), len(idx_b))


def sample_record(records: Record, rows: Sequence[int], k: int, seed: int) -> Record:
    """A record of k episodes for each row: k distinct probes in random order, one random episode each.

    With k at least the number of recorded episodes, the whole record is returned.
    """
    n_episodes = records["state"].shape[1]
    n_probes = len(PROBE_NAMES)
    per_probe = n_episodes // n_probes
    rng = np.random.default_rng(seed)
    if k >= n_episodes:
        cols = torch.arange(n_episodes).repeat(len(rows), 1)
    else:
        cols = torch.tensor(
            [[int(p) * per_probe + int(rng.integers(per_probe)) for p in rng.permutation(n_probes)[:k]] for _ in rows]
        )
    return {
        key: torch.stack([records[key][r][cols[i]] for i, r in enumerate(rows)])
        for key in ("state", "action", "opp_action")
    }


@dataclass
class HillData:
    """A population with its split, records and training targets.

    Rows of `records` and `targets` follow `ids`: training strategies first, then test strategies, then
    any extra training strategies.
    """

    population: list[dict]
    train: list[int]
    test: list[int]
    pool: list[int]
    ids: list[int]
    records: Record
    targets: Record
    train_rows: list[int]
    test_rows: list[int]

    @property
    def test_families(self) -> np.ndarray:
        return np.array([self.population[i]["family"] if self.population[i]["family"] != "static"
                         else self.population[i]["archetype"] for i in self.test])  # fmt: skip

    def params(self, rows: Sequence[int]) -> list[dict]:
        return [self.population[self.ids[r]]["params"] for r in rows]


def build_hill_data(
    seed: int = 0,
    n_train: int = 500,
    n_test: int = 200,
    n_pool: int = 100,
    episodes_per_probe: int = 3,
    n_target_rounds: int = 8,
    cross: bool = True,
    n_extra: int = 0,
    targets: str = "random",
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
) -> HillData:
    """Population, records and targets for training and testing readers.

    Args:
        seed: seed of the population, the split, the records and the targets.
        n_pool: opponents of the evaluation pool, the first training strategies.
        cross: spread the probe episodes over the training conditions (`record_probes_cross`); otherwise
            every probe episode is played under the standard condition.
        n_extra: extra training strategies from an independent draw. They are recorded with their own
            seed, so all other rows are the same as without them.
        targets: "random" (`record_targets`), "covering" (every training condition appears among the
            rounds) or "replay" (fresh replays of the recorded match-ups, `record_replays`).
    """
    torch.manual_seed(seed)
    kw = dict(observe_rules=observe_rules, device=device)
    pop, train_all, test_all = population(seed=seed)
    train, test = train_all[:n_train], test_all[:n_test]
    ids = train + test
    if cross:
        records = record_probes_cross(pop, ids, episodes_per_probe, seed=seed, **kw)
    else:
        records = record_probes(pop, ids, STANDARD_CONDITION, episodes_per_probe, seed=seed, **kw)

    def make_targets(rows: list[int], target_seed: int) -> Record:
        conditions = None
        if targets == "covering":
            conditions = covering_conditions(len(rows), train, n_target_rounds, target_seed, TRAIN_CONDITIONS)
        return record_targets(pop, rows, train, n_target_rounds, seed=target_seed, conditions=conditions, **kw)

    tgt = make_targets(ids, seed)
    train_rows, test_rows = list(range(len(train))), list(range(len(train), len(ids)))
    if n_extra > 0:
        extra_seed = seed + 7919
        extra = extra_population(n_extra, extra_seed)
        extra_ids = list(range(len(pop), len(pop) + len(extra)))
        pop = pop + extra
        rec_x = record_probes_cross(pop, extra_ids, episodes_per_probe, seed=extra_seed, chunk=2048, **kw)
        records = {k: torch.cat([records[k], rec_x[k]]) if k != "probe" else records[k] for k in records}
        tgt_x = make_targets(extra_ids, extra_seed)
        tgt = {k: torch.cat([tgt[k], tgt_x[k]]) for k in tgt}
        train_rows += list(range(len(ids), len(ids) + len(extra_ids)))
        ids = ids + extra_ids
    if targets == "replay":
        dev = torch.device(device)
        with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
            tgt = record_replays(pop, ids, records, seed=seed, **kw)
    return HillData(pop, train, test, train[:n_pool], ids, records, tgt, train_rows, test_rows)


def population_margins(
    data: HillData, n_starts: int = 2, *, seed: int = 0, device: torch.device | str = "cpu", block: int = 500
) -> tuple[Tensor, Tensor]:
    """Payoff labels for the readers that learn from outcomes rather than records.

    Returns the margin of every training row against each original training strategy under the standard
    condition [len(train_rows), len(train)] and the mask of usable cells (a strategy against itself is
    left out). Each block of rows has its own seed, `seed` plus the block's first row.
    """
    ids = [data.ids[r] for r in data.train_rows]
    margins = torch.zeros(len(ids), len(data.train))
    for b0 in range(0, len(ids), block):
        margins[b0 : b0 + block] = matchups(data.population, ids[b0 : b0 + block], data.train, STANDARD_CONDITION,
                                            n_starts, seed=seed + b0, device=device, chunk=8192).cpu()  # fmt: skip
    mask = torch.ones_like(margins)
    diagonal = torch.arange(len(data.train))
    mask[diagonal, diagonal] = 0.0
    return margins, mask
