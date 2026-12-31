"""Tune the reader's memory on the record at test time; the PlayRead rows of Tables 3 and 14.

With one recorded hand hidden from the memory, the memory tokens are tuned by Adam so that the reader
predicts the strategy's actions in that hand. No weight changes and no payoff is used.

  --stage select  a grid of (steps, lr) on the validation strategies of the population, per record regime and
                  budget 4, 16, 64. Criterion: mean payoff Spearman over the validation strategies and the
                  readers. A setting is adopted when it beats the plain read by more than 0.002; among the
                  settings within 0.002 of the best, the gentlest (smallest lr, then fewest steps) is taken.
  --stage test    plain and tuned reads of both held-out sets for every reader with the chosen settings.
                  The tables print the reader mean next to the baselines of --baselines.

The paper selects with the readers main and main2 and reports main, main2 and main3:

    python experiments/leduc/tune_memory.py --stage select --readers main,main2
    python experiments/leduc/tune_memory.py --stage test --readers main,main2,main3 \
        --baselines results/leduc/reader_main.pt
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from playread.data.leduc import (
    BUDGETS,
    EXTRA_HANDS,
    HELDOUT_SETS,
    N_PROBE_TOKEN,
    REGIMES,
    TRAIN_RECORD_SEED,
    build_records,
    build_split,
    heldout_sets,
    rank_correlation,
)
from playread.evaluation.metrics import spearman
from playread.games.leduc import LeducTree, exploitabilities
from playread.models.leduc import LeducPlayRead
from playread.training.leduc import tuned_tables
from playread.utils import setup

GRID = "0:0,30:0.01,100:0.01,300:0.01,100:0.03,10:0.003,30:0.003,100:0.003,300:0.003,30:0.001,100:0.001,300:0.001"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["select", "test"])
    p.add_argument("--readers", default="main,main2", help="run tags of experiments/leduc/train_reader.py")
    p.add_argument("--checkpoint_pattern", default="checkpoints/leduc/reader_{}.pt")
    p.add_argument("--grid", default=GRID, help="steps:lr settings")
    p.add_argument("--select_budgets", default="4,16,64")
    p.add_argument("--seed", type=int, default=0, help="population seed of the readers")
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--select_out", default="results/leduc/memory_select.json")
    p.add_argument("--choice", default="results/leduc/memory_choice.json")
    p.add_argument("--test_out", default="results/leduc/memory_test.json")
    p.add_argument("--baselines", default="", help="result file of train_reader.py with the baseline rows")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def choose(scores: dict, readers, grid, regimes, budgets, log) -> dict:
    choice = {}
    for m in regimes:
        for k in budgets:
            table = {f"{s}:{lr}": float(np.mean([scores[f"{name}_{m}_k{k}_steps{s}_lr{lr}"] for name in readers]))
                     for s, lr in grid}  # fmt: skip
            plain, top = table["0:0.0"], max(table.values())
            close = [x for x, v in table.items() if v >= top - 0.002]
            gentlest = min(close, key=lambda x: (float(x.split(":")[1]), int(x.split(":")[0])))
            pick = gentlest if table[gentlest] > plain + 0.002 else "0:0.0"
            steps, lr = pick.split(":")
            choice[f"{m}_k{k}"] = dict(
                steps=int(steps), lr=float(lr), criterion=table[pick], untuned=plain, table=table
            )
            log(f"  {m} k={k}: " + "  ".join(f"{x} {v:.4f}" for x, v in table.items()) + f"  -> {pick}")
    return choice


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads).info
    tree = LeducTree()
    split = build_split(tree, seed=a.seed, log=log)
    pool = split.pool
    kmax = max(BUDGETS)
    readers = {}
    for tag in a.readers.split(","):
        model = LeducPlayRead(tree, d=a.d, heads=a.heads, enc_layers=a.enc_layers, dec_layers=a.dec_layers,
                              n_probe=N_PROBE_TOKEN)  # fmt: skip
        model.load_state_dict(torch.load(a.checkpoint_pattern.format(tag), map_location="cpu"))
        model.to(a.device).eval().requires_grad_(False)
        readers["ours" if not readers else f"ours_{tag}"] = model
    grid = [(int(s), float(lr)) for s, lr in (x.split(":") for x in a.grid.split(","))]

    if a.stage == "select":
        rows = list(split.val_rows)
        truth = tree.margins(split.tables[rows], pool)
        seed = TRAIN_RECORD_SEED + a.seed
        records = {m: build_records(tree, split.tables[rows], split.opponents(m), kmax + EXTRA_HANDS, seed, m, ids=rows)
                   for m in REGIMES}  # fmt: skip
        budgets = [int(x) for x in a.select_budgets.split(",")]
        scores = load_json(a.select_out)
        for name, model in readers.items():
            for m in REGIMES:
                for k in budgets:
                    for steps, lr in grid:
                        key = f"{name}_{m}_k{k}_steps{steps}_lr{lr}"
                        if key in scores:
                            continue
                        tables = tuned_tables(model, records[m], list(range(len(rows))), k, steps, lr)
                        scores[key] = float(np.nanmean(spearman(tree.margins(tables, pool), truth)))
                        log(f"{key}: validation payoff Spearman {scores[key]:.4f}")
                        save_json(scores, a.select_out)
        save_json(choose(scores, readers, grid, REGIMES, budgets, log), a.choice)
        log(f"saved {a.choice}")
        return

    choice = load_json(a.choice)
    tests = heldout_sets(tree, a.n_test, seed=a.seed, log=log)
    out = load_json(a.test_out)
    for i, name in enumerate(HELDOUT_SETS):
        tables = tests[name][0]
        rows = list(range(len(tables)))
        truth, expl_true = tree.margins(tables, pool), exploitabilities(tables, a.workers)
        records = split.test_records(tables, kmax, i)
        for m in REGIMES:
            for k in BUDGETS:
                c = choice.get(f"{m}_k{k}", dict(steps=0, lr=0.0))
                for reader, model in readers.items():
                    for kind, steps in (("plain", 0), ("tuned", c["steps"])):
                        key = f"{name}_{m}_k{k}_{reader}_{kind}"
                        if key in out:
                            continue
                        read = tuned_tables(model, records[m], rows, k, steps, c["lr"])
                        pred = tree.margins(read, pool)
                        out[key] = dict(
                            payoff=float(np.nanmean(spearman(pred, truth))),
                            expl=rank_correlation(exploitabilities(read, a.workers), expl_true),
                            mae=float(np.abs(pred - truth).mean()), steps=steps, lr=c["lr"],
                        )  # fmt: skip
                        log(f"{key}: payoff Spearman {out[key]['payoff']:.4f}, exploitability {out[key]['expl']:.4f}")
                        save_json(out, a.test_out)

    log(f"\nmeans over {len(readers)} readers, payoff / exploitability Spearman")
    for name in HELDOUT_SETS:
        for m in REGIMES:
            for k in BUDGETS:
                cells = []
                for kind in ("plain", "tuned"):
                    v = [out[f"{name}_{m}_k{k}_{r}_{kind}"] for r in readers]
                    cells.append(
                        f"{kind} {np.mean([x['payoff'] for x in v]):.3f} / {np.mean([x['expl'] for x in v]):.3f}"
                    )
                log(f"  {name:5s} {m:5s} k={k:2d}: " + "   ".join(cells))

    if a.baselines:
        base = torch.load(a.baselines, map_location="cpu", weights_only=False)["scores"]
        log("\nTable 14, probe records: payoff Spearman k = 1, 4, 16, 64 | exploitability Spearman k = 1, 4, 16, 64")
        for name in HELDOUT_SETS:
            for method in ("tabular", "shrinkage", "basis"):
                pay = [np.nanmean(base[(name, "probe", k)][method]["spearman"]) for k in BUDGETS]
                exp = [base[(name, "probe", k)][method]["expl_spearman"] for k in BUDGETS]
                log(f"  {name:5s} {method:9s} " + " ".join(f"{v:.3f}" for v in pay + exp))
            v = [[out[f"{name}_probe_k{k}_{r}_tuned"] for r in readers] for k in BUDGETS]
            pay = [np.mean([x["payoff"] for x in row]) for row in v]
            exp = [np.mean([x["expl"] for x in row]) for row in v]
            log(f"  {name:5s} {'PlayRead':9s} " + " ".join(f"{v:.3f}" for v in pay + exp))


if __name__ == "__main__":
    main()
