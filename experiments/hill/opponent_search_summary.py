"""Predicted and realized strength of searched opponents per reader, on the first 40 held-out strategies
(Figure 4a).

Every reader searched for an opponent against its own inferred policy with the same budget per strategy
(`opponent_search.py`). Reported per reader: the margin it predicted its opponent would win by, the margin
that opponent realized against the original, and their gap (the overstatement); and two references, the
best opponent of the pool and a random admissible opponent. Prompt-DT ran on the first 40 held-out
strategies only (one file per cell); the other readers ran on all 200, and their first 40 rows are the
same strategies.

    python experiments/hill/opponent_search_summary.py
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

FILES = {
    "PlayRead": "opponent_search_playread.pt",
    "ANP reader": "opponent_search_anp.pt",
    "behavioral cloning": "opponent_search_bc.pt",
    "context reader, our recipe": "opponent_search_context_window.pt",
    "Prompt-DT, published": "opponent_search_prompt_dt_n40_{cell}.pt",
}
CELLS = ((18, 8), (18, 4), (1, 8), (1, 4))  # (budget, condition)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/hill")
    p.add_argument("--n", type=int, default=40, help="the first n held-out strategies")
    p.add_argument("--out", default="results/hill/opponent_search_summary.json")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    N = a.n
    out = {}
    print(
        f"the first {N} held-out strategies; margins of the searched opponent over the strategy (higher is a "
        f"stronger opponent)"
    )
    print(f"{'':30}" + "".join(f"{f'k={k} c{c}':>34}" for k, c in CELLS))
    print(f"{'':30}" + "".join(f"{'predicted':>11}{'realized':>11}{'gap':>12}" for _ in CELLS))
    for name, file in FILES.items():
        line = f"{name:30}"
        out[name] = {}
        for k, c in CELLS:
            path = os.path.join(a.results, file.format(cell=f"k{k}c{c}"))
            key = f"k{k}_c{c}"
            runs = torch.load(path, weights_only=False).get("runs", {}) if os.path.exists(path) else {}
            if key not in runs:
                line += f"{'-':>34}"
                continue
            w = runs[key]["write"]
            pred, real = np.asarray(w["pred"], float)[:N], np.asarray(w["real"], float)[:N]
            gap, se = (pred - real).mean(), (pred - real).std() / np.sqrt(len(pred))
            out[name][key] = dict(
                pred=float(pred.mean()), real=float(real.mean()), gap=float(gap), gap_sd=float(se), n=len(pred)
            )
            line += f"{pred.mean():>11.3f}{real.mean():>11.3f}{gap:>8.3f}+-{se:.3f}"
        print(line)
    # The pool and random references do not depend on the reader.
    runs = torch.load(os.path.join(a.results, FILES["PlayRead"]), weights_only=False)["runs"]
    for label, field in (("best opponent of the pool", "pick"), ("a random admissible opponent", "random")):
        line = f"{label:30}"
        for k, c in CELLS:
            key = f"k{k}_c{c}"
            if key not in runs:
                line += f"{'-':>34}"
                continue
            v = np.asarray(runs[key][field]["real"], float)[:N]
            out.setdefault(label, {})[key] = dict(real=float(v.mean()))
            line += f"{'':>11}{v.mean():>11.3f}{'':>12}"
        print(line)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
