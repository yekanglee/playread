"""PlayRead given the record of another strategy, or a record of zeros (Table 2 and Appendix).

The weights carry what the training population teaches; the memory carries the evidence about one
strategy. Each test strategy is read three ways with the trained readers and no retraining, and each read
plays the pool as usual:
    own     its own record
    swap    another test strategy's record, a cyclic shift so that no strategy keeps its own
    blank   a record of zeros (no evidence; off the training distribution, for reference)
A swapped read is scored against the truth of the strategy it stands for and against the truth of the
strategy whose record it read; `movement` is the mean absolute change from the read with its own record.

    python experiments/hill/swapped_records.py --blank
    python experiments/hill/swapped_records.py --n_extra 0 --budgets 1 --conditions 8 \\
        --checkpoint checkpoints/hill/playread_flat-L1_x0_d128_l4_ep300_dag4b0.5_ts{seed}.ckpt \\
        --out results/hill/swapped_records_x0.pt
"""

from __future__ import annotations

import argparse
from functools import partial

import numpy as np
import torch

from playread.data.hill import Record, build_hill_data, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_table
from playread.models.playread import repeat_memory
from playread.rl.readers import CHECKPOINTS, load_reader
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population and records")
    p.add_argument("--n_extra", type=int, default=0, help="extra training strategies (the test records do not change)")
    p.add_argument("--train_seeds", default="0,1,2", help="training seeds of the readers")
    p.add_argument("--checkpoint", default=CHECKPOINTS["playread"], help="reader checkpoints, {seed} = training seed")
    p.add_argument("--budgets", default="1,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--swaps", type=int, default=2, help="cyclic shifts of the records")
    p.add_argument("--blank", action="store_true", help="also read a record of zeros")
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="results/hill/swapped_records.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def variants(record: Record, swaps: int, blank: bool) -> dict[str, tuple[Record, torch.Tensor | None]]:
    """The records to read, by name, each with the permutation of strategies it applies (None: no swap)."""
    n = record["state"].shape[0]
    out = {"own": (record, None)}
    for w in range(swaps):
        perm = (torch.arange(n) + 1 + w * (n // 3)) % n
        out[f"swap{w}"] = ({x: record[x][perm] for x in record}, perm)
    if blank:
        out["blank"] = ({x: torch.zeros_like(record[x]) for x in record}, None)
    return out


def main() -> None:
    a = parse_args()
    log = setup()
    dev, M = a.device, a.n_starts
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out, truth, data.test_families, log.info)
    opponents = [data.population[i]["params"] for i in data.pool]
    n_test = len(data.test_rows)
    seeds = [int(x) for x in a.train_seeds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    names = ["own"] + [f"swap{w}" for w in range(a.swaps)] + (["blank"] if a.blank else [])

    for ts in seeds:
        model = load_reader("playread", a.checkpoint.format(seed=ts), dev)
        for k in budgets:
            record = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
            for name, (rec, perm) in variants(record, a.swaps, a.blank).items():
                for c in conditions:
                    key = f"playread_ts{ts}@k{k}-{name}"
                    if store.has(key, c):
                        continue
                    torch.manual_seed(6000 + 100 * ts + 10 * k + c)
                    with torch.no_grad():
                        memory = repeat_memory(
                            model.memory(*(rec[x].to(dev) for x in ("state", "action", "opp_action"))), M
                        )
                        pred = payoff_table(partial(model.player, memory, False), n_test, opponents, c, M, device=dev)
                    extra = {}
                    if perm is not None:
                        extra["spearman_source"] = spearman(pred.numpy(), truth[c][perm].numpy())
                    own = store.results.get(f"playread_ts{ts}@k{k}-own", {}).get(c)
                    if name != "own" and own is not None:
                        extra["movement"] = float((pred - own["pred"]).abs().mean())
                    store.add(key, c, pred, **extra)
        del model

    log.info("mean over training seeds: Spearman against the truth of the strategy read")
    for k in budgets:
        for c in conditions:
            for name in names:
                entries = [store.results[f"playread_ts{ts}@k{k}-{name}"][c] for ts in seeds]
                line = f"  k={k:2d} c{c} {name:6s}: {np.mean([np.nanmean(e['spearman']) for e in entries]):.4f}"
                if "spearman_source" in entries[0]:
                    source = np.mean([np.nanmean(e["spearman_source"]) for e in entries])
                    line += f"  against the strategy whose record it read {source:.4f}"
                if "movement" in entries[0]:
                    line += f"  movement {np.mean([e['movement'] for e in entries]):.4f}"
                log.info(line)
            swaps = [np.nanmean(store.results[f"playread_ts{ts}@k{k}-swap{w}"][c]["spearman"])
                     for ts in seeds for w in range(a.swaps)]  # fmt: skip
            if swaps:
                log.info("  k=%2d c%d swaps averaged: %.4f", k, c, np.mean(swaps))


if __name__ == "__main__":
    main()
