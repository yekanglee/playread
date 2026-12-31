"""Table 19: Spearman under each rule, mean over the 221 library strategies and the training seeds.

Beside every row sit the rule's mean score and the truth's split-half reliability. The prior never plays,
so what it loses under a rule is how much the rule reordered the truth.

    python experiments/ipd/rule_report.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

LABELS = {
    "standard": "standard",
    "game43": "temptation 4",
    "noise05": "noise 0.05",
    "turns100": "100 turns",
    "turns50": "50 turns",
    "probend": "random end",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="sampled", choices=["sampled", "greedy"])
    p.add_argument("--rules", default="standard,game43,noise05,turns100,turns50,probend")
    p.add_argument("--methods", default="count,anp,ours,prior")
    p.add_argument("--mt_steps", type=int, default=100, help="memory-tuning steps of the ours cells")
    p.add_argument("--out", default="results/ipd")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    cells, meta = {}, {}
    for path in sorted(glob.glob(os.path.join(a.out, "rule_*.json"))):
        d = json.loads(Path(path).read_text())
        meta[d["rule"]] = (d["mean_score"], d["reliability"])
        for key, v in d["cells"].items():
            m = re.fullmatch(r"(ours|count|anp|prior)_s(\d+)_(sampled|greedy|point)(_mt\d+)?", key)
            if not m or m.group(3) not in (a.mode, "point"):
                continue
            tuned = f"_mt{a.mt_steps}" if m.group(1) == "ours" and a.mt_steps else ""
            if (m.group(4) or "") != tuned:
                continue
            cells.setdefault(d["rule"], {}).setdefault(m.group(1), []).append(v["mean"])
    rules = [r for r in a.rules.split(",") if r in cells]
    methods = [m for m in a.methods.split(",") if any(m in cells[r] for r in rules)]
    print(f"{a.mode} play, Spearman over the 215 non-probe library opponents, mean over the 221 strategies")
    print(f"{'method':8s} | " + " ".join(f"{LABELS[r]:>13s}" for r in rules))
    for m in methods:
        row = []
        for r in rules:
            v = cells[r].get(m, [])
            row.append(f"{np.mean(v):.3f} [{len(v)}]" if v else "--")
        print(f"{m:8s} | " + " ".join(f"{x:>13s}" for x in row))
    print(f"{'score':8s} | " + " ".join(f"{meta[r][0]:13.3f}" for r in rules))
    print(f"{'reliab.':8s} | " + " ".join(f"{meta[r][1]:13.3f}" for r in rules))
    print("[n] is the number of training seeds averaged.")


if __name__ == "__main__":
    main()
