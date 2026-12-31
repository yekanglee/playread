"""The parts of the unseen-conditions table that no reader script produces.

The readers are scored in conditions 0 and 6 by their own scripts with --conditions 0,6 (train_playread.py,
train_baselines.py, train_bc.py). This script adds two rows.
  ceiling  the true strategies through the same 8-start estimator, repeat r seeded 1600 + 100 r + condition
  rescore  readers whose prediction ignores the condition (embedding with a pairwise readout, Elo and
           Blade-Chest on 40 percent of the strategy's own results): their stored prediction is scored against
           the truth of each condition. It must be the same tensor in conditions 4 and 8, and rescoring it
           there must return the stored Spearman.

    python experiments/hill/heldout_conditions.py --stage ceiling --conditions 0,6
    python experiments/hill/heldout_conditions.py --stage rescore \
        --sources results/hill/embedding_x4500_ts0.pt,results/hill/blade_chest_x4500.pt,results/hill/elo_x4500.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from playread.data.hill import build_hill_data, population
from playread.evaluation.metrics import spearman
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_table
from playread.strategies.hill import ScriptedPolicy
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["ceiling", "rescore"])
    p.add_argument("--conditions", default="0,6", help="conditions to play (ceiling) or to score (rescore)")
    p.add_argument("--repeats", type=int, default=3, help="ceiling: independent repeats of the estimator")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--n_pool", type=int, default=100)
    p.add_argument("--sources", default="", help="rescore: comma-separated result files")
    p.add_argument("--keys", default="", help="rescore: comma-separated key prefixes (default every key)")
    p.add_argument("--suffix", default="_c06", help="rescore: output is <source without .pt><suffix>.pt")
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="results/hill/heldout_ceiling.pt", help="ceiling: result file")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def ceiling(a: argparse.Namespace, conditions: list[int], log) -> None:
    data = build_hill_data(device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out, truth, data.test_families, log.info)
    params = [data.population[i]["params"] for i in data.test]
    opponents = [data.population[i]["params"] for i in data.pool]
    for r in range(a.repeats):
        for c in conditions:
            key = f"ceiling@M{a.n_starts}_r{r}"
            if store.has(key, c):
                continue
            seed = 1600 + 100 * r + c
            torch.manual_seed(seed)
            with torch.no_grad():
                pred = payoff_table(lambda: ScriptedPolicy(params * a.n_starts, a.device), len(params), opponents, c,
                                    a.n_starts, device=a.device)  # fmt: skip
            store.add(key, c, pred, bias=float((pred - truth[c]).mean()), seed=seed)
    for c in conditions:
        v = [float(np.nanmean(store.results[f"ceiling@M{a.n_starts}_r{r}"][c]["spearman"])) for r in range(a.repeats)]
        log.info("ceiling condition %d: %s  mean %.4f", c, " ".join(f"{x:.4f}" for x in v), np.mean(v))


def rescore(a: argparse.Namespace, conditions: list[int], log) -> None:
    pop, train, test = population(seed=0)
    test, pool = test[: a.n_test], train[: a.n_pool]
    families = np.array([pop[i]["family"] if pop[i]["family"] != "static" else pop[i]["archetype"] for i in test])
    truth = load_truth(a.truth, test, pool)
    prefixes = tuple(x for x in a.keys.split(",") if x)
    for path in a.sources.split(","):
        source = torch.load(path, weights_only=False)
        store = ResultStore(path.removesuffix(".pt") + a.suffix + ".pt", truth, families, log.info)
        for key, entries in source.items():
            if key == "families" or (prefixes and not key.startswith(prefixes)):
                continue
            pred = entries[4]["pred"]
            assert torch.equal(pred, entries[8]["pred"]), (
                f"{path} {key}: the prediction differs between conditions 4 and 8"
            )
            for c in (4, 8):
                rho = float(np.nanmean(spearman(pred.numpy(), truth[c].numpy())))
                assert abs(rho - float(np.nanmean(entries[c]["spearman"]))) < 1e-9, (
                    f"{path} {key} c{c}: {rho} vs stored"
                )
            for c in conditions:
                if not store.has(key, c):
                    store.add(key, c, pred, reused_from=f"{path}[{key}][4]", condition_independent=True)


def main() -> None:
    a = parse_args()
    log = setup()
    conditions = [int(x) for x in a.conditions.split(",")]
    if a.stage == "ceiling":
        ceiling(a, conditions, log)
    else:
        rescore(a, conditions, log)
    log.info("done")


if __name__ == "__main__":
    main()
