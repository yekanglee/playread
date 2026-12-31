"""Win-loss agreement and payoff error in the hill game (appendix on win-loss agreement).

For each held-out strategy and pool opponent, the sign of the predicted payoff against the sign of the
true one, leaving out matchups whose true payoff lies within 0.02 of zero, and the mean absolute payoff
error beside it. Seen is the standard condition, unseen the first held-out condition; 1 and 18 episodes;
mean over three training seeds. The methods are read from the prediction files of train_bc.py and
train_playread.py (no memory tuning). With --floor the original strategies are replayed through the same
8-start estimator, which bounds what any method can reach.

    python experiments/hill/winloss.py [--floor]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from playread.data.hill import build_hill_data, matchups, population
from playread.evaluation.metrics import mae, sign_accuracy
from playread.evaluation.results import load_truth
from playread.games.hill import HELDOUT_CONDITIONS, STANDARD_CONDITION
from playread.utils import setup

# (label, result file, prediction key); {ts} ("" or "_ts<seed>"), {seed} and {k} are filled in.
METHODS = (
    ("behavioral cloning, per strategy", "bc_seed0{ts}.pt", "bc-fair@k{k}"),
    ("PlayRead without memory tuning", "playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.pt",
     "flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}@k{k}"),
)  # fmt: skip
SEEDS = (0, 1, 2)
BUDGETS = (1, 18)
CONDITIONS = (STANDARD_CONDITION, HELDOUT_CONDITIONS[0])  # seen, unseen


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/hill", help="folder of the prediction files")
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--floor", action="store_true", help="replay the originals through the estimator")
    p.add_argument("--seed", type=int, default=0, help="population and split")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--out", default="results/hill/winloss.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup()
    _, train, test = population(seed=a.seed)
    truth = {c: t.numpy().astype(float) for c, t in load_truth(a.truth, test, train[:100]).items()}
    out = {}
    print(f"{'method':34s} {'win-loss %: k1 seen/unseen, k18 seen/unseen':44s} payoff error: same order")
    for label, file, key in METHODS:
        acc, err = [], []
        for k in BUDGETS:
            for c in CONDITIONS:
                a_, m_ = [], []
                for s in SEEDS:
                    ts = "" if s == 0 else f"_ts{s}"
                    d = torch.load(os.path.join(a.results, file.format(ts=ts, seed=s)), weights_only=False)
                    pred = d[key.format(ts=ts, seed=s, k=k)][c]["pred"].numpy().astype(float)
                    a_.append(np.nanmean(sign_accuracy(pred, truth[c])))
                    m_.append(np.nanmean(mae(pred, truth[c])))
                acc.append(100 * float(np.mean(a_)))
                err.append(float(np.mean(m_)))
                out[f"{label}|k{k}|c{c}"] = dict(win_loss=acc[-1], payoff_error=err[-1])
        print(f"{label:34s} " + " ".join(f"{x:5.1f}" for x in acc) + "      " + " ".join(f"{x:.3f}" for x in err))

    if a.floor:
        data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=a.device)
        test_ids = [data.ids[r] for r in data.test_rows]
        for c in CONDITIONS:
            a_, m_ = [], []
            for s in SEEDS:
                pred = matchups(data.population, test_ids, data.pool, c, a.n_starts, seed=900 + s, device=a.device,
                                chunk=8192).cpu().numpy()  # fmt: skip
                a_.append(np.nanmean(sign_accuracy(pred, truth[c])))
                m_.append(np.nanmean(mae(pred, truth[c])))
                out[f"originals through the estimator|c{c}|r{s}"] = dict(win_loss=100 * float(a_[-1]),
                                                                         payoff_error=float(m_[-1]))  # fmt: skip
            log.info("originals through the estimator, condition %d: win-loss %.1f  payoff error %.3f",
                     c, 100 * np.mean(a_), np.mean(m_))  # fmt: skip
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
