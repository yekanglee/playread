"""Overcooked results from the saved predictions (Figure 5a,b and Table 13); no GPU and no new games.

For every method and record budget, over the held-out strategies of the four layouts (readers averaged over
their training seeds first):

  rho         Spearman across the 100 pool partners
  mae         mean absolute error in soups per game
  inter       Spearman after the strategy and partner main effects are removed
  regret      soups per game lost by teaming the strategy with the partner predicted best instead of its
              truly best partner
  regret_rel  the same as a fraction of what a uniformly random partner loses
  top5        how many of the five truly best partners are among the five predicted best

each with a bootstrap interval, over all strategies, per kind (human proxies, PPO agents) and per layout.

    python experiments/overcooked/analysis.py    # -> results/overcooked/p2/analysis.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor

from playread.data.overcooked import LAYOUTS_USED, score_metrics
from playread.evaluation.metrics import bootstrap_ci

BUDGETS = (1, 2, 4, 8)
ORDER = (  # the columns of Table 13, then the readers trained with PlayRead's recipe
    "playread-mt",
    "anp_nodag",
    "cnp_nodag",
    "setenc_nodag",
    "promptdt_nodag",
    "embed",
    "bc-selected",
    "no-read prior",
    "random partner",
    "ceiling",
    "playread",
    "anp",
    "cnp",
    "setenc",
    "promptdt_ourrecipe",
)
TABLES = (
    ("rho", "Spearman across partners", "{:.3f}"),
    ("mae", "absolute error, soups per game", "{:.2f}"),
    ("inter", "interaction Spearman", "{:.3f}"),
    ("regret", "partner-selection regret, soups per game", "{:.2f}"),
    ("regret_rel", "regret relative to a random partner", "{:.2f}"),
    ("top5", "of the five best partners, found among the five predicted best", "{:.2f}"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="results/overcooked/p2")
    p.add_argument("--pred_dir", default="", help="default: --data_dir")
    p.add_argument("--out", default="", help="default: <pred_dir>/analysis.json")
    return p.parse_args()


def load_truth(data_dir: str) -> dict[str, dict]:
    out = {}
    for layout in LAYOUTS_USED:
        d = torch.load(os.path.join(data_dir, f"data_{layout}.pt"), weights_only=False)
        out[layout] = {
            "truth": d["truth"].float().mean(-1),
            "ceiling": d["truth2"].float()[..., :16].mean(-1),  # the reader's estimator: 16 independent games
            "prior": d["prior"].mean(0, keepdim=True).expand(len(d["test"]), -1).clone(),
            "kind": np.array([d["strats"][i]["kind"] for i in d["test"]]),
        }
    return out


def load_predictions(pred_dir: str) -> dict[str, dict[int, dict]]:
    """method -> training seed -> (layout, k) -> predictions [n_test, n_pool]."""
    preds: dict[str, dict[int, dict]] = {}
    for path in sorted(glob.glob(os.path.join(pred_dir, "preds_*_s*.pt"))):
        method, seed = re.fullmatch(r"preds_(.+)_s(\d+)\.pt", os.path.basename(path)).groups()
        pr = torch.load(path, weights_only=False)
        if method == "bc":  # one file holds the selected variant and the proxies' recipe
            for key, v in pr.items():
                if isinstance(key, tuple) and len(key) == 3 and not key[2].endswith(":variant"):
                    preds.setdefault(key[2], {}).setdefault(int(seed), {})[key[:2]] = v
        else:
            preds.setdefault(method, {})[int(seed)] = pr
    return preds


def partner_selection(pred: Tensor, truth: Tensor) -> dict[str, np.ndarray]:
    # the same tie breaks for every method
    pred = pred + 1e-6 * torch.randn(pred.shape, generator=torch.Generator().manual_seed(0))
    best = truth.max(1).values
    chosen = truth.gather(1, pred.argmax(1, keepdim=True))[:, 0]
    random_loss = best - truth.mean(1)
    top_true, top_pred = truth.topk(5, 1).indices, pred.topk(5, 1).indices
    top5 = torch.tensor([len(set(a.tolist()) & set(b.tolist())) for a, b in zip(top_true, top_pred)]).float()
    return {
        "regret": ((best - chosen) / 20.0).numpy(),
        "regret_rel": ((best - chosen) / random_loss.clamp(min=1e-6)).numpy(),
        "top5": top5.numpy(),
    }


def boot(x: np.ndarray) -> tuple[float, float, float]:
    mean, (lo, hi) = bootstrap_ci(x)
    return mean, lo, hi


def main() -> None:
    a = parse_args()
    pred_dir = a.pred_dir or a.data_dir
    out_path = a.out or os.path.join(pred_dir, "analysis.json")
    T = load_truth(a.data_dir)
    P = load_predictions(pred_dir)

    def seeds_of(method: str) -> Callable[[str, int], list[Tensor]]:
        return lambda layout, k: [P[method][s][(layout, k)] for s in P[method] if (layout, k) in P[method][s]]

    methods = {m: seeds_of(m) for m in P}
    methods["no-read prior"] = lambda layout, k: [T[layout]["prior"]]
    methods["ceiling"] = lambda layout, k: [T[layout]["ceiling"]]
    methods["random partner"] = lambda layout, k: [
        torch.rand(T[layout]["truth"].shape, generator=torch.Generator().manual_seed(5 + k))
    ]

    def per_strategy(get, layout: str, k: int) -> dict[str, np.ndarray] | None:
        """Metrics per held-out strategy, averaged over the method's seeds."""
        preds = get(layout, k)
        if not preds:
            return None
        truth = T[layout]["truth"]
        ms = [{**score_metrics(p, truth), **partner_selection(p, truth)} for p in preds]
        return {key: np.nanmean(np.stack([m[key] for m in ms]), 0) for key in ms[0]}

    kinds = np.concatenate([T[layout]["kind"] for layout in LAYOUTS_USED])
    out: dict[str, dict] = {}
    for name, get in methods.items():
        for k in BUDGETS:
            per_layout = {layout: per_strategy(get, layout, k) for layout in LAYOUTS_USED}
            if any(v is None for v in per_layout.values()):
                continue
            row = {}
            for key in per_layout[LAYOUTS_USED[0]]:
                v = np.concatenate([per_layout[layout][key] for layout in LAYOUTS_USED])
                row[key] = {
                    "all": boot(v),
                    "human": boot(v[kinds == "bc"]),
                    "ppo": boot(v[kinds == "ppo"]),
                    **{layout: boot(per_layout[layout][key]) for layout in LAYOUTS_USED},
                }
            row["n_seeds"] = len(get(LAYOUTS_USED[0], k))
            out.setdefault(name, {})[k] = row
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)

    shown = [m for m in ORDER if m in out]
    for key, title, fmt in TABLES:
        print(f"\n== {title} (all strategies | human proxies | PPO agents)")
        for m in shown:
            cells = [
                f"   k={k} " + " | ".join(fmt.format(out[m][k][key][g][0]) for g in ("all", "human", "ppo"))
                for k in BUDGETS
                if k in out[m]
            ]
            print(f"  {m:16s}" + "".join(cells))
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
