"""Choose the memory tuning for agents outside the population, on validation agents only. Table 11.

The memory of a reader is tuned on the record itself (leave one episode, or one block of steps, out).
Steps and learning rate are chosen on the 30 validation PPO agents of rl_agents.py --set train (new seeds and
opponents, never a test agent) with the original checkpoints, under the two trained conditions with a
validation truth. The context-window reader gets the same operation on its prompt values and its own
choice from the same grid. Runs with different spacings, blocks or grids can share one --out file.

Criterion: mean validation Spearman over budgets, conditions and seeds; a setting is adopted only when it
beats no tuning by more than 0.002. With --per_budget, each budget gets its own setting: among the
settings within 0.002 of the best, the lowest learning rate, then the best score (no tuning if it is
within 0.002).

    python experiments/hill/rl_tune_memory.py
    python experiments/hill/rl_tune_memory.py --budgets 1 --stride 1 --block 20 --grid 0:0,100:0.01,300:0.01
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import torch

from playread.data.hill import population, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.rollout import payoff_table
from playread.models.playread import repeat_memory
from playread.rl.readers import CHECKPOINTS, load_reader
from playread.training.memory_tuning import tune_context_window, tune_memory
from playread.utils import setup

THRESHOLD = 0.002


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readers", default="playread,context_window")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--budgets", default="6,18")
    p.add_argument("--grid", default="0:0,30:0.01,100:0.01,300:0.01,100:0.03",
                   help="steps:lr[:kv] entries; kv tunes the keys too")  # fmt: skip
    p.add_argument("--stride", type=int, default=5, help="PlayRead's steps between memory moments")
    p.add_argument("--trust_region", type=float, default=0.0)
    p.add_argument("--deterministic", action="store_true", help="the tuned PlayRead plays its mean action")
    p.add_argument("--block", type=int, default=0, help="hide blocks of this many steps instead of episodes")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--checkpoint", action="append", default=[], metavar="KIND=PATTERN")
    p.add_argument("--agents", default="results/hill/rl_train", help="the training agents (rl_agents.py)")
    p.add_argument("--out", default="results/hill/rl_tune_memory.json")
    p.add_argument("--choice", default="results/hill/rl_tune_memory_choice.json")
    p.add_argument("--per_budget", action="store_true", help="choose a setting per budget")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def parse_setting(setting: str) -> dict:
    """'300_lr0.01_kv_s1_b20' -> steps, learning rate, keys tuned, spacing of moments, hidden block."""
    steps, rest = setting.split("_lr")
    parts = rest.split("_")
    return dict(
        steps=int(steps), lr=float(parts[0]), tune_keys="kv" in parts,
        stride=next((int(x[1:]) for x in parts[1:] if x.startswith("s")), 5),
        block=next((int(x[1:]) for x in parts[1:] if x.startswith("b")), 0),
    )  # fmt: skip


def criterion_table(out: dict, kind: str, seeds, budgets, conditions) -> dict[str, float]:
    """Mean validation Spearman of every setting run for all seeds, budgets and conditions."""
    settings = sorted({key.split("_steps", 1)[1].rsplit("_c", 1)[0] for key in out if key.startswith(kind + "_")})
    table = {}
    for setting in settings:
        keys = [f"{kind}_ts{s}_k{k}_steps{setting}_c{c}" for s in seeds for k in budgets for c in conditions]
        if all(key in out for key in keys):
            table[setting] = float(np.mean([out[key]["spearman"] for key in keys]))
    return table


def choose(table: dict[str, float], untuned: str, gentle: bool = False) -> str:
    """The best setting, or with `gentle` the lowest learning rate within THRESHOLD of the best (then the
    best score); `untuned` unless the pick beats it by more than THRESHOLD."""
    pick = max(table, key=table.get)
    if gentle:
        band = [s for s in table if table[s] >= table[pick] - THRESHOLD]
        pick = min(band, key=lambda s: (parse_setting(s)["lr"], -table[s]))
    return pick if table[pick] > table[untuned] + THRESHOLD else untuned


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    dev, M = a.device, a.n_starts
    pop, train, _ = population(seed=a.seed)
    pool = [pop[i]["params"] for i in train[:100]]
    D = torch.load(f"{a.agents}/data.pt", weights_only=False)
    val = list(D["validation"])
    conditions = sorted(D["val_truth"])
    log.info("%d validation agents, conditions %s; the test agents are not loaded", len(val), conditions)
    seeds = [int(x) for x in a.seeds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    grid = [(int(x[0]), float(x[1]), len(x) > 2 and x[2] == "kv") for x in (y.split(":") for y in a.grid.split(","))]
    patterns = dict(CHECKPOINTS, **dict(x.split("=", 1) for x in a.checkpoint))

    def suffix(keys: bool) -> str:
        s = "_kv" if keys else ""
        s += f"_s{a.stride}" if a.stride != 5 else ""
        s += f"_b{a.block}" if a.block else ""
        s += f"_tr{a.trust_region}" if a.trust_region else ""
        return s + ("_det" if a.deterministic else "")

    def load_json(path: str) -> dict:
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            return json.load(f)

    out = load_json(a.out)
    readers = a.readers.split(",")
    for kind in readers:
        for s in seeds:
            build_kw = dict(stride=a.stride) if kind == "playread" else {}
            model = load_reader(kind, patterns[kind].format(seed=s), dev, **build_kw)
            for k in budgets:
                sub = sample_record(D["records"], val, k, 7 + k)
                for steps, lr, keys in grid:
                    name = f"{kind}_ts{s}_k{k}_steps{steps}_lr{lr}{suffix(keys)}"
                    if all(f"{name}_c{c}" in out for c in conditions):
                        continue
                    if kind == "playread":
                        key_parts, values, secs = tune_memory(model, sub, steps, lr, dev, seed=s, tune_keys=keys,
                                                              block=a.block, trust_region=a.trust_region)  # fmt: skip
                        make_player = partial(model.player, repeat_memory((key_parts, values), M), a.deterministic)
                    else:
                        cache, secs = tune_context_window(model, sub, steps, lr, dev, 4242 + k, seed=s, tune_keys=keys,
                                                          block=a.block)  # fmt: skip
                        make_player = partial(model.player, cache)
                    for c in conditions:
                        torch.manual_seed(4100 + 100 * s + 10 * k + c)
                        with torch.no_grad():
                            pred = payoff_table(make_player, len(val), pool, c, M, device=dev)
                        rho = float(np.nanmean(spearman(pred.numpy(), D["val_truth"][c].numpy())))
                        err = float((pred - D["val_truth"][c]).abs().mean())
                        out[f"{name}_c{c}"] = dict(spearman=rho, mae=err, tune_seconds=secs)
                        log.info("%s c%d: validation Spearman %.4f  MAE %.4f  (tuning %.0fs)", name, c, rho, err, secs)
                        with open(a.out, "w") as f:
                            json.dump(out, f, indent=1)
            del model

    choice = load_json(a.choice)
    for kind in readers:
        groups = [[k] for k in budgets] if a.per_budget else [budgets]
        for group in groups:
            table = criterion_table(out, kind, seeds, group, conditions)
            for setting, value in table.items():
                log.info("  %14s k%s steps_lr %-24s: criterion %.4f", kind, group, setting, value)
            untuned = "0_lr0.0" + suffix(False)
            if a.per_budget:  # zero steps at the trained spacing; the block makes no difference then
                untuned = next((x for x in table if x.startswith("0_lr") and parse_setting(x)["stride"] == 5
                                and "det" not in x), untuned)  # fmt: skip
            if untuned not in table:
                continue
            pick = choose(table, untuned, gentle=a.per_budget)
            entry = dict(parse_setting(pick), setting=pick, criterion=table[pick], untuned=table[untuned], table=table)
            if a.per_budget:
                choice.setdefault(kind, {})[str(group[0])] = entry
            else:
                choice[kind] = entry
            log.info("  %s k%s: chosen %s (%.4f against %.4f untuned)", kind, group, pick, table[pick], table[untuned])
    with open(a.choice, "w") as f:
        json.dump(choice, f, indent=1)
    log.info("saved %s and %s", a.out, a.choice)


if __name__ == "__main__":
    main()
