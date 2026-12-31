"""A 2048-start reference for the payoffs of the test strategies against the pool (Appendix, records and truth).

The 32-start truth that every table scores against is itself noisy. This reference plays the original
strategies from 2048 starts in four independent quarters, reports its own split-half reliability, and
scores the 32-start truth against it; that agreement caps any method that predicts a payoff without
playing. Predictions stored by other scripts (ResultStore files) can be scored on the same footing.

    python experiments/hill/reference_truth.py --stage truth
    python experiments/hill/reference_truth.py --stage score --score "PlayRead=results/hill/playread_<run>.pt:<run>@k18"
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from playread.data.hill import build_hill_data, matchups, population
from playread.evaluation.metrics import spearman
from playread.evaluation.results import load_truth
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["truth", "score"])
    p.add_argument("--seed", type=int, default=0, help="population and records")
    p.add_argument("--n_sub", type=int, default=200, help="test strategies in the reference (200: all)")
    p.add_argument("--sub_seed", type=int, default=51)
    p.add_argument("--starts", type=int, default=2048)
    p.add_argument("--quarters", type=int, default=4)
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--score", action="append", default=[], metavar="LABEL=FILE:KEY",
                   help="a stored prediction to score against the reference")  # fmt: skip
    p.add_argument("--out", default="results/hill/reference_truth.pt")
    p.add_argument("--scores", default="results/hill/reference_truth.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def subsample(n_test: int, n_sub: int, seed: int) -> list[int]:
    return sorted(np.random.default_rng(seed).choice(n_test, n_sub, replace=False).tolist())


def stage_truth(a: argparse.Namespace, conditions: list[int], log) -> None:
    # The scripted action noise continues the global random stream after the data step.
    data = build_hill_data(seed=a.seed, device=a.device)
    rows = subsample(len(data.test), a.n_sub, a.sub_seed)
    ids = [data.test[r] for r in rows]
    out = torch.load(a.out, weights_only=False) if os.path.exists(a.out) else dict(rows=rows, starts=a.starts,
                                                                                    quarters={})  # fmt: skip
    if out["rows"] != rows or out["starts"] != a.starts:
        raise ValueError(f"{a.out} holds another subsample or number of starts")
    per_quarter = a.starts // a.quarters
    log(f"reference: {len(ids)} of {len(data.test)} test strategies x {len(data.pool)} pool opponents, "
        f"{a.starts} starts in {a.quarters} quarters of {per_quarter}")  # fmt: skip
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for c in conditions:
        for q in range(a.quarters):
            key = f"c{c}_q{q}"
            if key in out["quarters"]:
                continue
            t0 = time.time()
            out["quarters"][key] = matchups(data.population, ids, data.pool, c, per_quarter, seed=51000 + 100 * c + q,
                                            device=a.device, chunk=1024)  # fmt: skip
            torch.save(out, a.out)
            log(f"  {key}: {tuple(out['quarters'][key].shape)} in {time.time() - t0:.0f}s")
        if a.quarters < 2 or not all(f"c{c}_q{q}" in out["quarters"] for q in range(a.quarters)):
            continue
        Q = [out["quarters"][f"c{c}_q{q}"] for q in range(a.quarters)]
        h = a.quarters // 2
        half_a, half_b = sum(Q[:h]) / h, sum(Q[h:]) / (a.quarters - h)
        rel = float(np.nanmean(spearman(half_a.numpy(), half_b.numpy())))
        log(f"c{c}: the reference's own split-half ({a.starts // 2} vs {a.starts // 2} starts) {rel:.4f} "
            f"-> reliability {2 * rel / (1 + rel):.4f}")  # fmt: skip
    log(f"saved {a.out}")


def stage_score(a: argparse.Namespace, conditions: list[int], log) -> None:
    pop, train, test = population(seed=a.seed)
    pool = train[:100]
    stored = torch.load(a.out, weights_only=False)
    rows = stored["rows"]
    reference = {c: torch.stack([stored["quarters"][f"c{c}_q{q}"] for q in range(a.quarters)]).mean(0)
                 for c in conditions}  # fmt: skip
    truth32 = load_truth(a.truth, test, pool)
    preds = {"the 32-start truth": {c: truth32[c] for c in conditions}}
    for entry in a.score:
        label, rest = entry.split("=", 1)
        path, key = rest.rsplit(":", 1)
        results = torch.load(path, weights_only=False)
        preds[label] = {c: results[key][c]["pred"] for c in conditions}

    log(f"{len(rows)} test strategies x {len(pool)} pool opponents; per-strategy Spearman, mean over strategies")
    log(f"{'':40}" + "".join(f"{f'vs reference c{c}':>20}" for c in conditions)
        + "".join(f"{f'vs 32-start c{c}':>20}" for c in conditions))  # fmt: skip
    scores = {}
    for name, pred in preds.items():
        line = f"{name:40}"
        scores[name] = {}
        for base, tag in ((reference, "ref"), ({c: truth32[c][rows] for c in conditions}, "t32")):
            for c in conditions:
                p = pred[c][rows].numpy() if pred[c].shape[0] == len(test) else pred[c].numpy()
                rho = spearman(p, base[c].numpy())
                mean = float(np.nanmean(rho))
                scores[name][f"{tag}_c{c}"] = dict(mean=mean, sd=float(np.nanstd(rho) / np.sqrt(len(rows))))
                line += f"{mean:>14.4f} +-{scores[name][f'{tag}_c{c}']['sd']:.3f}"
        log(line)
    os.makedirs(os.path.dirname(a.scores) or ".", exist_ok=True)
    with open(a.scores, "w") as f:
        json.dump(scores, f, indent=1)
    log(f"saved {a.scores}")


def main() -> None:
    a = parse_args()
    log = setup().info
    conditions = [int(x) for x in a.conditions.split(",")]
    (stage_truth if a.stage == "truth" else stage_score)(a, conditions, log)


if __name__ == "__main__":
    main()
