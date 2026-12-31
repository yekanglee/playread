"""Memory tuning of PlayRead on the hill game: chosen on validation strategies, then scored (Table 1).

The memory values built from a record are tuned on the record itself (one episode, or one block of
steps, hidden at a time) with keys and weights fixed; see playread.training.memory_tuning.

--stage select   scores a grid of steps and learning rates on the validation strategies of
                 make_validation.py, never a test strategy, and writes the choice. Criterion: mean
                 validation Spearman over training seeds, budgets and conditions; a setting is adopted
                 only when it beats no tuning by more than 0.001. When the choice file already holds a
                 choice (for instance from another spacing of moments), it is replaced only when the new
                 one beats it by more than 0.001.
--stage test     scores the chosen setting on the test strategies, with the untuned read in the same
                 run and seeds, so the difference is paired.

Table 1 uses one choice for one episode and one for 6 and 18 episodes; the choice file is named by the
budgets (results/hill/tune_memory_choice_k1.json, ..._k6-18.json):

    python experiments/hill/tune_memory.py --stage select --budgets 1 --block 20 \\
        --grid 0:0,30:0.01,100:0.01,300:0.01
    python experiments/hill/tune_memory.py --stage select --budgets 1 --block 20 --stride 1 \\
        --grid 0:0,30:0.01,100:0.01,300:0.01
    python experiments/hill/tune_memory.py --stage select --budgets 6,18 \\
        --grid 0:0,100:0.01,300:0.01,1000:0.01,300:0.003
    python experiments/hill/tune_memory.py --stage select --budgets 6,18 --stride 1 \\
        --grid 0:0,100:0.01,300:0.01,1000:0.01
    python experiments/hill/tune_memory.py --stage test --budgets 1
    python experiments/hill/tune_memory.py --stage test --budgets 6,18
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import torch

from playread.data.hill import build_hill_data, population, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_table
from playread.models.playread import repeat_memory
from playread.rl.readers import CHECKPOINTS, load_reader
from playread.training.memory_tuning import tune_memory
from playread.utils import setup

THRESHOLD = 0.001
TRAINED_STRIDE = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["select", "test"])
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--n_extra", type=int, default=4500, help="extra training strategies (test stage records)")
    p.add_argument("--train_seeds", default="0,1,2", help="training seeds of the readers")
    p.add_argument("--checkpoint", default=CHECKPOINTS["playread"], help="reader checkpoints, {seed} = training seed")
    p.add_argument("--budgets", default="6,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--n_starts", type=int, default=8)
    sel = p.add_argument_group("select stage")
    sel.add_argument("--grid", default="0:0,30:0.01,100:0.01,30:0.03,100:0.03", help="steps:lr pairs")
    sel.add_argument("--stride", type=int, default=TRAINED_STRIDE, help="steps between memory moments")
    sel.add_argument("--block", type=int, default=0, help="hide blocks of this many steps instead of episodes")
    sel.add_argument("--validation", default="results/hill/validation.pt", help="make_validation.py output")
    sel.add_argument("--n_pool", type=int, default=100, help="evaluation pool, the first training strategies")
    sel.add_argument("--scores", default="results/hill/tune_memory_validation.json")
    p.add_argument("--choice", default="", help="default: results/hill/tune_memory_choice_k<budgets joined by ->.json")
    p.add_argument("--truth", default="results/hill/truth32.pt", help="test stage")
    p.add_argument("--out", default="results/hill/tune_memory.pt", help="test stage")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def choice_path(a: argparse.Namespace) -> str:
    return a.choice or f"results/hill/tune_memory_choice_k{a.budgets.replace(',', '-')}.json"


def stage_select(a: argparse.Namespace, log) -> None:
    dev, M = a.device, a.n_starts
    pop, train, _ = population(seed=a.seed)
    opponents = [pop[i]["params"] for i in train[: a.n_pool]]
    V = torch.load(a.validation, weights_only=False)
    n_val = V["records"]["state"].shape[0]
    rows = list(range(n_val))
    seeds = [int(x) for x in a.train_seeds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    grid = [(int(s), float(lr)) for s, lr in (x.split(":") for x in a.grid.split(","))]
    suffix = (f"_s{a.stride}" if a.stride != TRAINED_STRIDE else "") + (f"_b{a.block}" if a.block else "")
    log.info("%d validation strategies, spacing %d, block %d; the test strategies are not loaded", n_val, a.stride,
             a.block)  # fmt: skip

    scores = load_json(a.scores)
    for ts in seeds:
        model = load_reader("playread", a.checkpoint.format(seed=ts), dev, stride=a.stride)
        for k in budgets:
            record = sample_record(V["records"], rows, k, a.subset_seed + k)
            for steps, lr in grid:
                name = f"ts{ts}_k{k}_steps{steps}_lr{lr}{suffix}"
                if all(f"{name}_c{c}" in scores for c in conditions):
                    continue
                key_parts, values, secs = tune_memory(model, record, steps, lr, dev, seed=ts, block=a.block)
                memory = repeat_memory((key_parts, values), M)
                for c in conditions:
                    torch.manual_seed(4000 + 100 * ts + 10 * k + c)
                    with torch.no_grad():
                        pred = payoff_table(partial(model.player, memory, False), n_val, opponents, c, M, device=dev)
                    rho = float(np.nanmean(spearman(pred.numpy(), V["truth"][c].numpy())))
                    err = float((pred - V["truth"][c]).abs().mean())
                    scores[f"{name}_c{c}"] = dict(spearman=rho, mae=err, tune_seconds=secs)
                    log.info("%s c%d: validation Spearman %.4f  MAE %.4f  (tuning %.0fs)", name, c, rho, err, secs)
                    os.makedirs(os.path.dirname(a.scores) or ".", exist_ok=True)
                    with open(a.scores, "w") as f:
                        json.dump(scores, f, indent=1)
        del model

    table = {}
    for steps, lr in grid:
        cells = [f"ts{ts}_k{k}_steps{steps}_lr{lr}{suffix}_c{c}" for ts in seeds for k in budgets for c in conditions]
        values = [scores[x]["spearman"] for x in cells if x in scores]
        if values:
            table[(steps, lr)] = float(np.mean(values))
            log.info("  steps %4d lr %-6s: criterion %.4f (n=%d)", steps, lr, table[(steps, lr)], len(values))
    untuned = table.get((0, 0.0), -1.0)
    best = max(table, key=table.get)
    pick = best if table[best] > untuned + THRESHOLD else (0, 0.0)
    choice = dict(steps=pick[0], lr=pick[1], stride=a.stride, block=a.block, criterion=table[pick], baseline=untuned,
                  table={f"{s}:{lr}": v for (s, lr), v in table.items()})  # fmt: skip
    log.info("chosen: steps %d lr %g (criterion %.4f, no tuning %.4f)", pick[0], pick[1], table[pick], untuned)
    path = choice_path(a)
    previous = load_json(path)
    if previous and not choice["criterion"] > previous["criterion"] + THRESHOLD:
        log.info("kept the earlier choice in %s (criterion %.4f)", path, previous["criterion"])
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(choice, f, indent=1)
    log.info("saved %s", path)


def stage_test(a: argparse.Namespace, log) -> None:
    dev, M = a.device, a.n_starts
    choice = load_json(choice_path(a))
    if not choice:
        raise FileNotFoundError(f"no choice in {choice_path(a)}: run --stage select first")
    steps, lr, block = int(choice["steps"]), float(choice["lr"]), int(choice.get("block", 0))
    stride = int(choice.get("stride", TRAINED_STRIDE))
    log.info("setting chosen on validation strategies: steps %d, lr %g, spacing %d, block %d", steps, lr, stride,
             block)  # fmt: skip
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out, truth, data.test_families, log.info)
    opponents = [data.population[i]["params"] for i in data.pool]
    n_test = len(data.test_rows)
    seeds = [int(x) for x in a.train_seeds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    # The untuned read keeps the trained spacing of moments.
    variants = (("", 0, TRAINED_STRIDE), ("-tuned", steps, stride))
    for ts in seeds:
        models = {
            s: load_reader("playread", a.checkpoint.format(seed=ts), dev, stride=s) for s in {TRAINED_STRIDE, stride}
        }
        for k in budgets:
            record = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
            for tag, n_steps, s in variants:
                key = f"playread_ts{ts}@k{k}{tag}"
                if all(store.has(key, c) for c in conditions):
                    continue
                model = models[s]
                key_parts, values, secs = tune_memory(model, record, n_steps, lr, dev, seed=ts, block=block)
                memory = repeat_memory((key_parts, values), M)
                for c in conditions:
                    torch.manual_seed(4500 + 100 * ts + 10 * k + c)
                    with torch.no_grad():
                        pred = payoff_table(partial(model.player, memory, False), n_test, opponents, c, M, device=dev)
                    store.add(key, c, pred, tune_seconds=secs)
        del models

    log.info("mean over training seeds")
    for k in budgets:
        for c in conditions:
            rho = {tag: [np.nanmean(store.results[f"playread_ts{ts}@k{k}{tag}"][c]["spearman"]) for ts in seeds]
                   for tag, _, _ in variants}  # fmt: skip
            log.info("  k=%2d c%d: untuned %.4f  tuned %.4f  (%+.4f, n=%d)", k, c, np.mean(rho[""]),
                     np.mean(rho["-tuned"]), np.mean(rho["-tuned"]) - np.mean(rho[""]), len(seeds))  # fmt: skip


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    (stage_select if a.stage == "select" else stage_test)(a, log)


if __name__ == "__main__":
    main()
