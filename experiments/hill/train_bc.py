"""Behavioral cloning per test strategy, with its hyperparameters chosen on validation strategies.

Each test strategy's record (k episodes) is fitted by its own MLP. The number of steps and the weight
decay are chosen per budget by the payoff Spearman of 40 training strategies, outside the evaluation
pool, against the pool under two trained conditions, with 32-start ground truth. Table 1, BC row.

    python experiments/hill/train_bc.py --train_seed 0
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from playread.baselines.bc import fit_bc
from playread.data.hill import build_hill_data, matchups, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_rows
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population, records and targets")
    p.add_argument("--train_seed", type=int, default=0, help="initialization of every per-strategy fit")
    p.add_argument("--budgets", default="1,6,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--val_conditions", default="4,7")
    p.add_argument("--grid_steps", default="1000,2000,3000")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument(
        "--reuse_choice", default="", help="take each budget's choice from this results file and skip validation"
    )
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    data = build_hill_data(seed=a.seed, device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    name = f"bc_seed{a.seed}" + (f"_ts{a.train_seed}" if a.train_seed else "")
    store = ResultStore(a.out or f"results/hill/{name}.pt", truth, data.test_families, log.info)
    opponents = [data.population[i]["params"] for i in data.pool]
    budgets = [int(x) for x in a.budgets.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    val_conditions = [int(x) for x in a.val_conditions.split(",")]

    chosen = {}
    if a.reuse_choice:
        previous = torch.load(a.reuse_choice, weights_only=False)
        for k in budgets:
            cells = [v for c, v in previous[f"bc-fair@k{k}"].items() if isinstance(c, int)]
            choices = {(c["steps"], c["wd"]) for c in cells}
            if len(choices) != 1:
                raise ValueError(f"{a.reuse_choice}: budget {k} has several choices {choices}")
            chosen[k] = choices.pop()
            log.info("k=%d: reusing steps %d wd %s", k, *chosen[k])

    val_rows = data.train_rows[200:240]
    val_ids = [data.train[r] for r in val_rows]
    if not chosen:
        val_truth = {
            c: matchups(data.population, val_ids, data.pool, c, 32, seed=8000 + c, device=a.device).cpu()
            for c in val_conditions
        }
        log.info("validation truth for %d training strategies under conditions %s", len(val_ids), val_conditions)
    grid = [(int(s), wd) for s in a.grid_steps.split(",") for wd in (0.0, 0.1)]

    def fit_all(rec: dict, steps: int, wd: float) -> list:
        return [
            fit_bc(rec["state"][i], rec["action"][i], steps=steps, weight_decay=wd, seed=a.train_seed, device=a.device)
            for i in range(rec["state"].shape[0])
        ]

    for k in budgets:
        key = f"bc-fair@k{k}"
        if all(store.has(key, c) for c in conditions):
            continue
        scores = {}
        if k in chosen:
            best = chosen[k]
        else:
            val_rec = sample_record(data.records, val_rows, k, a.subset_seed + 1000 + k)
            for steps, wd in grid:
                players = fit_all(val_rec, steps, wd)
                scores[(steps, wd)] = float(np.mean([
                    np.nanmean(spearman(payoff_rows(players, opponents, c, a.n_starts, device=a.device).numpy(),
                                        val_truth[c].numpy()))
                    for c in val_conditions
                ]))  # fmt: skip
            best = max(scores, key=scores.get)
            log.info("k=%d: validation Spearman %s", k, "  ".join(f"{s}/{w} {v:.3f}" for (s, w), v in scores.items()))
        log.info("k=%d: chosen steps %d wd %s", k, *best)
        players = fit_all(sample_record(data.records, data.test_rows, k, a.subset_seed + k), *best)
        for c in conditions:
            if not store.has(key, c):
                pred = payoff_rows(players, opponents, c, a.n_starts, device=a.device)
                store.add(key, c, pred, steps=best[0], wd=best[1], val=scores)
    log.info("done")


if __name__ == "__main__":
    main()
