"""The changed-physics table of the hill game: Spearman from 18 and from 1 episode under each change,
mean over the training seeds.

Upper block: readers trained under random physics with the physical parameters as inputs, and the outcome
embedding given the physics (rule_outcome_predictor.py). Lower block: methods trained on the original
physics. The outcome embedding of the lower block has no labels under a changed rule, so its prediction
for the original physics (train_baselines.py --method embedding) is scored against the truth of the rule.

    python experiments/hill/rule_report.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from playread.evaluation.metrics import spearman
from playread.games.hill import STANDARD_CONDITION

UPPER = (
    ("PlayRead", "change", "playread_rules"),
    ("context-window reader", "change", "context_window_rules"),
    ("ANP reader", "change", "anp_rules"),
    ("CNP reader", "change", "cnp_rules"),
    ("pooled in-context embedding", "change", "set_encoder_rules"),
    ("embedding with a pairwise readout", "outcome", "rule"),
    ("the same labels, no parameter input", "outcome", "no_rule"),
)
LOWER = (
    ("PlayRead", "change", "playread"),
    ("context-window reader", "change", "context_window"),
    ("ANP reader", "change", "anp"),
    ("Prompt-DT", "change", "prompt_dt"),
    ("embedding with a pairwise readout", "embedding", "embedding_x4500"),
    ("behavioral cloning, per strategy", "change", "bc"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/hill")
    p.add_argument("--rules", default="speed,force,step")
    p.add_argument("--budgets", default="18,1")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--truth_starts", type=int, default=32)
    p.add_argument("--out", default="", help="default <results>/rule_report.json")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    rules, budgets = a.rules.split(","), [int(x) for x in a.budgets.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    change = {}
    for r in rules:
        change[r] = {}
        for path in sorted(glob.glob(os.path.join(a.results, f"rule_change_{r}*.json"))):
            change[r].update(json.loads(Path(path).read_text()))

    def outcome(tag: str, s: int) -> dict:
        path = os.path.join(a.results, f"rule_outcome_predictor_{tag}_ts{s}.json")
        return json.loads(Path(path).read_text()) if os.path.exists(path) else {}

    truth = {}
    for r in rules:
        path = os.path.join(a.results, f"rule_truth_{r}_M{a.truth_starts}.pt")
        if os.path.exists(path):
            truth[r] = torch.load(path, weights_only=False)["truth"].numpy()

    def embedding(stem: str, s: int, r: str, k: int) -> float | None:
        path = os.path.join(a.results, f"{stem}_ts{s}.pt")
        if r not in truth or not os.path.exists(path):
            return None
        entry = torch.load(path, weights_only=False).get(f"{stem}_ts{s}@k{k}", {}).get(STANDARD_CONDITION)
        return None if entry is None else float(np.nanmean(spearman(entry["pred"].numpy(), truth[r])))

    def cell(source: str, name: str, r: str, k: int) -> list[float]:
        if source == "change":
            v = [change[r].get(f"{name}_ts{s}_k{k}", {}).get("spearman") for s in seeds]
        elif source == "outcome":
            v = [outcome(name, s).get(f"{name}_ts{s}_{r}_k{k}", {}).get("spearman") for s in seeds]
        else:
            v = [embedding(name, s, r, k) for s in seeds]
        return [x for x in v if x is not None]

    table = {}
    head = f"{'method':38s}" + "".join(f" {r + ' ' + str(k):>11s}" for r in rules for k in budgets)
    for title, rows in (("trained under random physics, physical parameters as inputs", UPPER),
                        ("trained on the original physics", LOWER)):  # fmt: skip
        print(f"\n{title}\n{head}")
        for label, source, name in rows:
            line = f"  {label:36s}"
            for r in rules:
                for k in budgets:
                    v = cell(source, name, r, k)
                    mean = float(np.mean(v)) if v else None
                    table[f"{title}|{label}|{r}|k{k}"] = dict(mean=mean, n=len(v))
                    mark = f"[{len(v)}]" if len(v) != len(seeds) else "   "
                    line += f" {'--' if mean is None else f'{mean:.3f}':>8s}{mark}"
            print(line)
    out = a.out or os.path.join(a.results, "rule_report.json")
    Path(out).write_text(json.dumps(table, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
