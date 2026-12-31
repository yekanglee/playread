"""The outcome baseline given the condition as an input, with labels from every trained condition (Table 1).

The embedding baseline of train_baselines.py takes no condition and learns from labelled matches of the
standard condition, so it returns one prediction for all nine conditions. Here the pairwise readout also
receives the condition's (damping, wind), and the labels are spread over the six trained conditions with
the same total as the baseline's: each condition keeps a fixed sixth of the labelled cells. The encoder,
records, budgets, test strategies, readout steps and scoring are the baseline's. The held-out conditions
have no labels.

--condition_as e=f scores condition e with the condition input of f (Appendix: e0 read as e2).
The one-episode predictions in all nine conditions are saved as well (Figure 1).

    python experiments/hill/condition_readout.py --train_seed 0 --conditions 4,8,0,6
    python experiments/hill/condition_readout.py --train_seed 0 --conditions 0,2,8 --condition_as 0=2
"""

from __future__ import annotations

import argparse
import os

import torch
from torch import Tensor

from playread.baselines.condition_readout import predict, train_condition_readout
from playread.baselines.embedding import encode_all, train_encoder
from playread.data.hill import HillData, build_hill_data, matchups, population_margins, sample_record
from playread.evaluation.results import ResultStore, load_truth
from playread.games.hill import CONDITIONS, STANDARD_CONDITION, TRAIN_CONDITIONS
from playread.utils import setup

# A sixth of each trained condition's labelled cells: over six conditions, the label total of the baseline.
LABEL_SHARE = 0.16667


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population, records and labels")
    p.add_argument("--n_extra", type=int, default=4500, help="extra training strategies")
    p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--encoder_epochs", type=int, default=60)
    p.add_argument("--readout_steps", type=int, default=5000)
    p.add_argument("--label_starts", type=int, default=2, help="starts per outcome label")
    p.add_argument("--budgets", default="18,1")
    p.add_argument("--conditions", default="4,8,0,6")
    p.add_argument("--condition_as", default="", help="e=f pairs: score condition e with the input of f")
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--labels", default="results/hill", help="folder of the label caches")
    p.add_argument("--predictions", default="", help="default: results/hill/<run>_k1_predictions.pt")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def labels(a: argparse.Namespace, data: HillData, condition: int, log) -> Tensor:
    """Margins of every training row against each original training strategy under one condition.

    The standard condition shares its cache with train_baselines.py.
    """
    tag = "" if condition == STANDARD_CONDITION else f"c{condition}_"
    path = f"{a.labels}/labels_{tag}x{a.n_extra}_seed{a.seed}_M{a.label_starts}.pt"
    if os.path.exists(path):
        return torch.load(path)
    if condition == STANDARD_CONDITION:
        margins = population_margins(data, a.label_starts, seed=a.seed + 5, device=a.device)[0]
    else:
        ids = [data.ids[r] for r in data.train_rows]
        margins = torch.zeros(len(ids), len(data.train))
        for b0 in range(0, len(ids), 500):
            margins[b0 : b0 + 500] = matchups(data.population, ids[b0 : b0 + 500], data.train, condition,
                                              a.label_starts, seed=a.seed + 5 + b0, device=a.device,
                                              chunk=8192).cpu()  # fmt: skip
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(margins, path)
    log.info("labels under c%d: %s", condition, tuple(margins.shape))
    return margins


def main() -> None:
    a = parse_args()
    log = setup()
    dev = a.device
    name = f"condition_readout_x{a.n_extra}_ts{a.train_seed}" + (f"_pop{a.seed}" if a.seed else "")
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out or f"results/hill/{name}.pt", truth, data.test_families, log.info)
    conditions = [int(x) for x in a.conditions.split(",")]
    mapped = dict((int(e), int(f)) for e, f in (x.split("=") for x in a.condition_as.split(",") if x))
    log.info("labels under %s, scored under %s", list(TRAIN_CONDITIONS), conditions)

    margins = {c: labels(a, data, c, log) for c in TRAIN_CONDITIONS}
    mask = torch.ones_like(margins[TRAIN_CONDITIONS[0]])
    diagonal = torch.arange(len(data.train))
    mask[diagonal, diagonal] = 0.0

    encoder = train_encoder(data.records, data.train_rows, epochs=a.encoder_epochs, seed=a.train_seed, device=dev,
                            log=log.info)  # fmt: skip
    train_records = {x: data.records[x][data.train_rows] for x in ("state", "action", "opp_action")}
    e_train = encode_all(encoder, train_records, dev)
    readout = train_condition_readout(e_train, margins, mask, label_share=LABEL_SHARE, steps=a.readout_steps,
                                      seed=a.train_seed, device=dev, log=log.info)  # fmt: skip
    e_pool = e_train[: len(data.pool)]  # the pool are the first training rows

    e_test = encode_all(encoder, sample_record(data.records, data.test_rows, 1, a.subset_seed + 1), dev)
    preds = {c: predict(readout, e_test, e_pool, c).numpy() for c in range(len(CONDITIONS))}
    path = a.predictions or f"results/hill/{name}_k1_predictions.pt"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(preds, path)
    log.info("saved one-episode predictions in all nine conditions to %s", path)

    for k in map(int, a.budgets.split(",")):
        e_test = encode_all(encoder, sample_record(data.records, data.test_rows, k, a.subset_seed + k), dev)
        for c, c_input in [(c, c) for c in conditions] + [(c, mapped[c]) for c in conditions if c in mapped]:
            key = f"{name}@k{k}" + ("" if c_input == c else f"-as{c_input}")
            if not store.has(key, c):
                store.add(key, c, predict(readout, e_test, e_pool, c_input), labelled=c in TRAIN_CONDITIONS)
    log.info("done")


if __name__ == "__main__":
    main()
