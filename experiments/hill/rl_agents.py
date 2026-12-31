"""Train PPO agents in the hill game and record them like the scripted strategies.

--set test   the 90 agents read in Table 11: probe records and 32-start truth against the evaluation
             pool under the evaluation conditions.
--set train  the 300 agents that expand the training population in Table 12: probe records, target
             episodes and 32-start truth of 30 validation agents under two trained conditions. Needs
             the test agents, whose single opponents it avoids.

Opponents are training strategies outside the evaluation pool, never a probe or a test strategy, and
agents train under trained conditions only; both are checked. Each agent's margin against a stationary
and a random policy is logged. A rerun loads the agents and records already saved in --dir.

    python experiments/hill/rl_agents.py --set test
    python experiments/hill/rl_agents.py --set train
"""

from __future__ import annotations

import argparse
import os
from functools import partial

import numpy as np
import torch

from playread.data.hill import build_hill_data
from playread.evaluation.metrics import spearman
from playread.games.hill import HELDOUT_CONDITIONS, TRAIN_CONDITIONS, make_env
from playread.rl.agents import (
    TEST_COUNTS,
    TRAIN_COUNTS,
    AgentRecipe,
    draw_recipes,
    load_agents,
    save_agents,
    validation_split,
)
from playread.rl.ppo import AgentBank, AgentPolicy, RandomPolicy, StationaryPolicy, train_agents
from playread.rl.protocol import matchup_table, probe_records, target_episodes
from playread.strategies.hill import PROBES, ScriptedPolicy
from playread.utils import setup

TRUTH_HALF_STARTS = 16


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=["test", "train"], required=True)
    p.add_argument("--dir", default="", help="default results/hill/rl_<set>")
    p.add_argument("--test_dir", default="results/hill/rl_test", help="the test agents (--set train)")
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--rl_seed", type=int, default=None, help="recipes and PPO (default 21 test, 24 train)")
    p.add_argument("--n_val", type=int, default=30)
    p.add_argument("--conditions", default="4,8", help="truth of the test agents")
    p.add_argument("--val_conditions", default="4,7", help="truth of the validation agents")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def same_params(a: dict, b: dict) -> bool:
    return all(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) < 1e-9 for k in set(a) | set(b))


def check_leakage(recipes, data, played, log) -> None:
    opponents = sorted({j for r in recipes for j in r.opponents})
    train_ids = {data.ids[r] for r in data.train_rows}
    n_probe = sum(any(same_params(data.population[j]["params"], q) for q in PROBES.values()) for j in opponents)
    if not set(opponents) <= train_ids or set(opponents) & set(data.pool) or set(opponents) & set(data.test) or n_probe:
        raise RuntimeError("an agent trained against a pool opponent, a test strategy or a probe")
    declared = sorted({c for r in recipes for c in r.conditions})
    used = sorted({int(c) for c in np.unique(played) if c >= 0})
    if not set(declared) | set(used) <= set(TRAIN_CONDITIONS):
        raise RuntimeError("an agent trained under a held-out condition")
    log.info(
        "leakage: %d distinct scripted training opponents (of %d training strategies), none in the pool, the test "
        "strategies or the probes; conditions declared %s, played %s, held-out %s",
        len(opponents), len(train_ids), declared, used, list(HELDOUT_CONDITIONS),
    )  # fmt: skip


def check_identity(recipes, test_recipes, log) -> None:
    def triple(r: AgentRecipe):
        return r.kind, frozenset(r.opponents), r.seed

    singles = [{j for r in rs if r.kind.startswith("single") for j in r.opponents} for rs in (recipes, test_recipes)]
    if {triple(r) for r in recipes} & {triple(r) for r in test_recipes} or singles[0] & singles[1]:
        raise RuntimeError("a training agent repeats a test agent")
    if {r.seed for r in recipes} & {r.seed for r in test_recipes}:
        raise RuntimeError("training and test agents share a seed")
    pairs = {(r.kind, frozenset(r.opponents)) for r in test_recipes}
    shared = [r.kind for r in recipes if (r.kind, frozenset(r.opponents)) in pairs]
    log.info("identity: no recipe, opponent set and seed shared with a test agent; %d agents share recipe and "
             "opponent set with one (%s)", len(shared), ", ".join(sorted(set(shared))))  # fmt: skip


def margins_against(make_policy, n: int, opponent, condition: int, n_starts: int, seed: int, device) -> torch.Tensor:
    """Mean margin of n strategies over n_starts matches each against a fixed policy."""
    env = make_env(condition, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    with torch.no_grad():
        margin = env.match(make_policy(n * n_starts), opponent, n * n_starts, hard=True, generator=generator)
    return margin.view(n_starts, n).mean(0).cpu()


def truth_halves(make_policy, n: int, opponents, condition: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    halves = []
    for seed in (7001 + condition, 7101 + condition):
        torch.manual_seed(seed)
        halves.append(matchup_table(make_policy, n, opponents, condition, TRUTH_HALF_STARTS, seed=seed, device=device))
    return halves[0], halves[1]


def main() -> None:
    a = parse_args()
    log = setup()
    out_dir = a.dir or f"results/hill/rl_{a.set}"
    os.makedirs(out_dir, exist_ok=True)
    rl_seed = a.rl_seed if a.rl_seed is not None else {"test": 21, "train": 24}[a.set]
    dev = a.device
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    population = data.population
    allowed = [data.ids[r] for r in data.train_rows if data.ids[r] not in set(data.pool)]
    test_recipes = None
    if a.set == "train":
        test_recipes = [AgentRecipe(**r) for r in torch.load(f"{a.test_dir}/agents.pt", weights_only=False)["recipes"]]

    path = f"{out_dir}/agents.pt"
    if not os.path.exists(path):
        if a.set == "test":
            recipes = draw_recipes(population, allowed, TEST_COUNTS, seed=rl_seed, first_seed=1000)
            extra = {}
        else:
            singles = {j for r in test_recipes if r.kind.startswith("single") for j in r.opponents}
            recipes = draw_recipes(population, allowed, TRAIN_COUNTS, seed=rl_seed, first_seed=5000,
                                   single_excluded=singles)  # fmt: skip
            extra = dict(validation=validation_split(recipes, a.n_val))
        bank = AgentBank(len(recipes), history=[r.history for r in recipes], seeds=[r.seed for r in recipes])
        specs = [r.training_spec(population) for r in recipes]
        states, info = train_agents(bank, specs, seed=rl_seed, device=dev, log=log.info)
        save_agents(path, states, recipes, allowed=allowed, train_info=info, **extra)
        log.info("saved %d agents to %s", len(recipes), path)
    bank, recipes, saved = load_agents(path, dev)
    n = len(recipes)
    kinds = [r.kind for r in recipes]
    log.info(
        "%d agents: %s | iterations %s | with the opponent's last action %d", n,
        ", ".join(f"{k} {kinds.count(k)}" for k in dict.fromkeys(kinds)),
        ", ".join(f"{i}: {sum(r.iterations == i for r in recipes)}" for i in sorted({r.iterations for r in recipes})),
        sum(r.history for r in recipes),
    )  # fmt: skip
    check_leakage(recipes, data, saved["train_info"]["conditions"], log)
    if test_recipes is not None:
        check_identity(recipes, test_recipes, log)

    def agents(rows) -> AgentPolicy:
        return AgentPolicy(bank, torch.tensor(rows, device=dev))

    def tiled(policy_bank: AgentBank, n_agents: int, batch: int) -> AgentPolicy:
        return AgentPolicy(policy_bank, torch.arange(n_agents, device=dev).repeat(batch // n_agents))

    competence = (list(map(int, a.conditions.split(","))), 256) if a.set == "test" else ([4], 64)
    scripted = [population[i]["params"] for i in data.test]
    for c in competence[0]:
        for name, fixed in (("stationary", StationaryPolicy), ("random", RandomPolicy)):
            m = margins_against(partial(tiled, bank, n), n, fixed(), c, competence[1], 31 + c, dev)
            line = (f"competence @c{c} vs {name}: agents min {m.min():+.3f} median {m.median():+.3f}, "
                    f"{int((m > 0.2).sum())}/{n} above +0.2")  # fmt: skip
            if a.set == "test":
                s = margins_against(lambda b: ScriptedPolicy(scripted * (b // len(scripted)), dev), len(scripted),
                                    fixed(), c, competence[1], 31 + c, dev)  # fmt: skip
                line += f" | scripted test strategies min {s.min():+.3f} median {s.median():+.3f}"
            log.info(line)

    pool = [population[i]["params"] for i in data.pool]
    if a.set == "test":
        if not os.path.exists(f"{out_dir}/records.pt"):
            torch.manual_seed(2100)
            torch.save(probe_records(agents, n, seed=0, device=dev), f"{out_dir}/records.pt")
        if not os.path.exists(f"{out_dir}/truth32.pt"):
            truth, halves = {}, {}
            for c in map(int, a.conditions.split(",")):
                halves[c] = truth_halves(agents, n, pool, c, dev)
                truth[c] = (halves[c][0] + halves[c][1]) / 2
            torch.save(dict(truth=truth, halves=halves, M=2 * TRUTH_HALF_STARTS), f"{out_dir}/truth32.pt")
        halves = torch.load(f"{out_dir}/truth32.pt", weights_only=False)["halves"]
    else:
        if not os.path.exists(f"{out_dir}/data.pt"):
            val = saved["validation"]
            out = dict(validation=val, train=[i for i in range(n) if i not in set(val)])
            torch.manual_seed(2400)
            out["records"] = probe_records(agents, n, seed=2400, device=dev)
            torch.manual_seed(2402)
            out["targets"] = target_episodes(agents, n, [population[j]["params"] for j in data.train], 8, seed=2402,
                                             device=dev)  # fmt: skip
            out["val_truth"], out["val_halves"] = {}, {}
            for c in map(int, a.val_conditions.split(",")):
                h = truth_halves(lambda rows: agents([val[r] for r in rows]), len(val), pool, c, dev)
                out["val_truth"][c], out["val_halves"][c] = (h[0] + h[1]) / 2, h
            torch.save(out, f"{out_dir}/data.pt")
        halves = torch.load(f"{out_dir}/data.pt", weights_only=False)["val_halves"]
    for c, (h1, h2) in halves.items():
        rel = np.nanmean(spearman(h1.numpy(), h2.numpy()))
        log.info("truth @c%d: split-half Spearman %.3f, reliability of the 32-start truth %.3f", c, rel,
                 2 * rel / (1 + rel))  # fmt: skip
    log.info("done")


if __name__ == "__main__":
    main()
