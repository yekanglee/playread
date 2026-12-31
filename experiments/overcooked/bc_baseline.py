"""Per-strategy behavioral cloning on the record subsets the readers read.

Variants: early stopping on 15% of the record (val-es, up to 3000 steps) or 25, 50, 100 and 200 epochs (the
proxies' own schedule is 100), each played with and without the unstuck rule. For every budget the variant
with the highest mean Spearman across partners on the validation strategies is selected; cloning never uses
the population, so this is a held-out selection, and test strategies are never used for it. The selected
variant and the proxies' own recipe (100 epochs with the unstuck rule) are then fitted and played on the
test strategies.

    python experiments/overcooked/bc_baseline.py --seed 0

Writes <out_dir>/bc_val_s<seed>.pt (validation table) and preds_bc_s<seed>.pt; finished entries are kept.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from playread.data.overcooked import BC_VARIANTS, LAYOUTS_USED, fit_clones, load_data, play_clones, score_metrics
from playread.utils import setup

PROXY_RECIPE = ("ep100", True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layouts", default=",".join(LAYOUTS_USED))
    p.add_argument("--budgets", default="1,2,8,4")
    p.add_argument("--M_val", type=int, default=8, help="games per pair on validation strategies")
    p.add_argument("--M", type=int, default=16, help="games per pair on test strategies")
    p.add_argument("--data_dir", default="results/overcooked/p2")
    p.add_argument("--out_dir", default="", help="default: --data_dir")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def variant_name(variant: str, unstuck: bool) -> str:
    return variant + ("+u" if unstuck else "")


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    out_dir = a.out_dir or a.data_dir
    os.makedirs(out_dir, exist_ok=True)
    data = load_data(a.data_dir, a.layouts.split(","), a.device)
    val_path = os.path.join(out_dir, f"bc_val_s{a.seed}.pt")
    preds_path = os.path.join(out_dir, f"preds_bc_s{a.seed}.pt")
    V = torch.load(val_path, weights_only=False) if os.path.exists(val_path) else {}
    preds = torch.load(preds_path, weights_only=False) if os.path.exists(preds_path) else {}
    variants = [(v, unstuck) for v in BC_VARIANTS for unstuck in (False, True)]

    for k in map(int, a.budgets.split(",")):
        for layout in data.layouts:
            split = data.splits[layout]
            truth = split.val_truth.mean(-1)
            for variant in BC_VARIANTS:
                if (layout, k, variant, True) in V:
                    continue
                clones = fit_clones(data, layout, split.val, k, variant, seed=a.seed)
                for unstuck in (False, True):
                    pred = play_clones(data, layout, clones, unstuck, a.M_val, seed=a.seed, tag=k)
                    V[(layout, k, variant, unstuck)] = {
                        m: float(np.nanmean(x)) for m, x in score_metrics(pred, truth).items()
                    }
                torch.save(V, val_path)
            log.info(
                f"validation k={k} {layout}: "
                + ", ".join(f"{variant_name(*v)} {V[(layout, k, *v)]['rho']:.3f}" for v in variants)
            )

        score = {v: np.mean([V[(layout, k, *v)]["rho"] for layout in data.layouts]) for v in variants}
        best = max(score, key=score.get)
        V[("selected", k)] = best
        torch.save(V, val_path)
        inter = np.mean([V[(layout, k, *best)]["inter"] for layout in data.layouts])
        log.info(
            f"k={k}: selected {variant_name(*best)} (validation Spearman {score[best]:.3f}, interaction {inter:.3f})"
        )

        for layout in data.layouts:
            for key, (variant, unstuck) in (("bc-selected", best), ("bc-carroll(ep100+unstuck)", PROXY_RECIPE)):
                if (layout, k, key) in preds:
                    continue
                clones = fit_clones(data, layout, data.splits[layout].test, k, variant, seed=a.seed)
                preds[(layout, k, key)] = play_clones(data, layout, clones, unstuck, a.M, seed=a.seed + 50, tag=k)
                preds[(layout, k, key + ":variant")] = (variant, unstuck)
                torch.save(preds, preds_path)
            log.info(f"test predictions k={k} {layout} done")
    log.info("done")


if __name__ == "__main__":
    main()
