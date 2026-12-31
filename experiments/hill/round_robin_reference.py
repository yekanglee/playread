"""A 2048-start reference for the round robin among the held-out strategies (Table 10).

The 32-start truth of `round_robin.py` is itself noisy. This reference plays the original strategies from
2048 starts in four quarters, reports its own split-half reliability, and scores the 32-start truth, the
8-start ceiling and every method of the round robin against it. Row Spearman is taken over the 199
opponents of each row, as in `round_robin.py`.

    python experiments/hill/round_robin_reference.py --stage truth
    python experiments/hill/round_robin_reference.py --stage score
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
from playread.evaluation.round_robin import off_diagonal
from playread.utils import setup

SEEDED_READERS = (
    ("PlayRead", "playread"), ("CNP reader", "cnp"), ("ANP reader", "anp"),
    ("Prompt-DT (published)", "prompt_dt"), ("context reader (our recipe)", "context_window"),
)  # fmt: skip
SINGLE_READERS = (("outcome embedding + readout", "embed"), ("behavioral cloning", "bc"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["truth", "score"])
    p.add_argument("--seed", type=int, default=0, help="population, records and split")
    p.add_argument("--starts", type=int, default=2048)
    p.add_argument("--quarters", type=int, default=4)
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--budget", type=int, default=18)
    p.add_argument("--parts", default="results/hill/round_robin_parts", help="parts folder of round_robin.py")
    p.add_argument("--out", default="results/hill/round_robin_reference.pt")
    p.add_argument("--scores", default="results/hill/round_robin_reference.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def stage_truth(a: argparse.Namespace, conditions: list[int], log) -> None:
    # The scripted action noise continues the global random stream after the data step.
    data = build_hill_data(seed=a.seed, device=a.device)
    ids = list(data.test)
    out = torch.load(a.out, weights_only=False) if os.path.exists(a.out) else dict(starts=a.starts, quarters={})
    per_quarter = a.starts // a.quarters
    n = len(ids)
    log(f"round robin reference: {n} x {n} held-out strategies, {a.starts} starts in {a.quarters} quarters")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for c in conditions:
        for q in range(a.quarters):
            key = f"c{c}_q{q}"
            if key in out["quarters"]:
                continue
            t0 = time.time()
            out["quarters"][key] = matchups(
                data.population, ids, ids, c, per_quarter, seed=52000 + 100 * c + q, device=a.device, chunk=1024
            )
            torch.save(out, a.out)
            log(f"  {key}: {tuple(out['quarters'][key].shape)} in {time.time() - t0:.0f}s")
        if a.quarters < 2:
            continue
        Q = [out["quarters"][f"c{c}_q{q}"] for q in range(a.quarters)]
        h = a.quarters // 2
        half_a, half_b = sum(Q[:h]) / h, sum(Q[h:]) / (a.quarters - h)
        rel = float(np.nanmean(spearman(off_diagonal(half_a.numpy()), off_diagonal(half_b.numpy()))))
        log(
            f"c{c}: the reference's own split-half ({a.starts // 2} vs {a.starts // 2}) {rel:.4f} "
            f"-> reliability {2 * rel / (1 + rel):.4f}"
        )
    log(f"saved {a.out}")


def stage_score(a: argparse.Namespace, conditions: list[int], log) -> None:
    _, _, test = population(seed=a.seed)
    stored = torch.load(a.out, weights_only=False)
    reference = {
        c: torch.stack([stored["quarters"][f"c{c}_q{q}"] for q in range(a.quarters)]).mean(0) for c in conditions
    }
    k = a.budget

    def part(name: str, c: int) -> torch.Tensor:
        return torch.load(f"{a.parts}/{name}_k{k}_c{c}.pt", weights_only=False)["P"]

    def exists(name: str) -> bool:
        return os.path.exists(f"{a.parts}/{name}_k{k}_c{conditions[0]}.pt")

    truth32 = {c: torch.load(f"{a.parts}/truth_c{c}.pt", weights_only=False)["T"] for c in conditions}
    ceiling = {c: torch.load(f"{a.parts}/ceiling_k0_c{c}.pt", weights_only=False)["P"] for c in conditions}
    preds = {"the 32-start truth (the paper's)": truth32, "originals through the M=8 estimator": ceiling}
    for label, stem in SEEDED_READERS:
        names = [f"{stem}_ts{t}" for t in range(3) if exists(f"{stem}_ts{t}")]
        if names:
            preds[label + (" (per seed)" if len(names) > 1 else "")] = {
                c: [part(s, c) for s in names] for c in conditions
            }
    for label, name in SINGLE_READERS:
        if exists(name):
            preds[label] = {c: part(name, c) for c in conditions}

    log(
        f"\nround robin, k = {k}; per-strategy Spearman over the 199 opponents, mean over the {len(test)} "
        f"held-out strategies"
    )
    log(
        f"{'':44}"
        + "".join(f"{f'vs reference c{c}':>20}" for c in conditions)
        + "".join(f"{f'vs 32-start c{c}':>20}" for c in conditions)
    )
    scores = {}
    for name, pred in preds.items():
        line = f"{name:44}"
        scores[name] = {}
        for base, tag in ((reference, "ref"), (truth32, "t32")):
            for c in conditions:
                ps = pred[c] if isinstance(pred[c], list) else [pred[c]]
                rhos = [spearman(off_diagonal(p.numpy()), off_diagonal(base[c].numpy())) for p in ps]
                mean = float(np.mean([np.nanmean(r) for r in rhos]))
                sd = float(np.nanstd(np.concatenate(rhos)) / np.sqrt(len(test)))
                scores[name][f"{tag}_c{c}"] = dict(mean=mean, sd=sd, n_seeds=len(ps))
                line += f"{mean:>14.4f} +-{sd:.3f}"
        log(line)
    with open(a.scores, "w") as f:
        json.dump(scores, f, indent=1)
    log(f"saved {a.scores}")


def main() -> None:
    a = parse_args()
    log = setup().info
    conditions = [int(x) for x in a.conditions.split(",")]
    if a.stage == "truth":
        stage_truth(a, conditions, log)
    else:
        stage_score(a, conditions, log)


if __name__ == "__main__":
    main()
