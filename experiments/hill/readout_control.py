"""PlayRead's read of a record, mapped to payoffs by a pairwise readout instead of play (Table 1).

The mean memory value that PlayRead's policy receives takes the place of the contrastive embedding of
the outcome baseline. The same antisymmetric readout is trained on the same labelled matches of the
standard condition and predicts each test strategy's margins against the pool with no play, so its
prediction is the same under every condition. The readers are the trained Table 1 checkpoints and stay
frozen; only the readout is trained.

    python experiments/hill/readout_control.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from torch import Tensor

from playread.baselines.embedding import train_readout
from playread.data.hill import Record, build_hill_data, population_margins, sample_record
from playread.evaluation.results import ResultStore, load_truth
from playread.models.playread import PlayRead
from playread.rl.readers import CHECKPOINTS, load_reader
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population, records and labels")
    p.add_argument("--n_extra", type=int, default=4500, help="extra training strategies")
    p.add_argument("--train_seeds", default="0,1,2", help="training seeds of the readers")
    p.add_argument("--checkpoint", default=CHECKPOINTS["playread"], help="reader checkpoints, {seed} = training seed")
    p.add_argument("--readout_steps", type=int, default=5000)
    p.add_argument("--label_starts", type=int, default=2, help="starts per outcome label")
    p.add_argument("--budgets", default="1,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--labels", default="", help="cache of the outcome labels, shared with train_baselines.py")
    p.add_argument("--out", default="results/hill/readout_control.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def mean_memory_value(model: PlayRead, record: Record, device: torch.device | str, chunk: int = 100) -> Tensor:
    """The mean over moments of the memory values of each strategy's record [n, d]."""
    out = []
    with torch.no_grad():
        for c0 in range(0, record["state"].shape[0], chunk):
            _, values = model.memory(
                *(record[x][c0 : c0 + chunk].to(device) for x in ("state", "action", "opp_action"))
            )
            out.append(values.mean(1))
    return torch.cat(out)


def main() -> None:
    a = parse_args()
    log = setup()
    dev = a.device
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out, truth, data.test_families, log.info)
    conditions = [int(x) for x in a.conditions.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    seeds = [int(x) for x in a.train_seeds.split(",")]

    path = a.labels or f"results/hill/labels_x{a.n_extra}_seed{a.seed}_M{a.label_starts}.pt"
    if os.path.exists(path):
        margins = torch.load(path)
        mask = torch.ones_like(margins)
        diagonal = torch.arange(len(data.train))
        mask[diagonal, diagonal] = 0.0
        log.info("loaded labels %s", path)
    else:
        margins, mask = population_margins(data, a.label_starts, seed=a.seed + 5, device=dev)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(margins, path)

    n_pool = len(data.pool)  # the pool are the first training rows
    train_records = {x: data.records[x][data.train_rows] for x in ("state", "action", "opp_action")}
    for ts in seeds:
        keys = {k: f"readout_control_ts{ts}@k{k}" for k in budgets}
        if all(store.has(key, c) for key in keys.values() for c in conditions):
            continue
        model = load_reader("playread", a.checkpoint.format(seed=ts), dev)
        e_train = mean_memory_value(model, train_records, dev)
        readout = train_readout(e_train, margins, mask, steps=a.readout_steps, seed=a.seed + 100 * ts, device=dev,
                                log=log.info)  # fmt: skip
        e_pool = e_train[:n_pool]
        for k, key in keys.items():
            e_test = mean_memory_value(model, sample_record(data.records, data.test_rows, k, a.subset_seed + k), dev)
            with torch.no_grad():
                pred = torch.stack([readout(e[None].expand(n_pool, -1), e_pool) for e in e_test]).cpu()
            for c in conditions:
                if not store.has(key, c):
                    store.add(key, c, pred)

    log.info("mean over training seeds")
    for k in budgets:
        for c in conditions:
            rho = [np.nanmean(store.results[f"readout_control_ts{ts}@k{k}"][c]["spearman"]) for ts in seeds]
            log.info("  k=%2d c%d: Spearman %.4f (sd %.4f, n=%d)", k, c, np.mean(rho), np.std(rho), len(rho))


if __name__ == "__main__":
    main()
