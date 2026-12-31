"""Tune PlayRead's memory on the record of each held-out Overcooked strategy (playread.data.overcooked.MemoryTuning).

Per-strategy cloning overtakes the reader at 8 recorded games because it fits that one strategy. The reader's
per-strategy state is its memory, so the same fitting can be done there without touching a weight: with one
recorded game hidden from the memory, the memory values are tuned so that the reader predicts the strategy's
actions in it. No score and no truth is used.

  --stage select  the 60 validation strategies of every layout (test strategies are not read): every setting
                  of --grid (steps:lr pairs, with --stride, --block, --trust_region) at each budget; one result
                  file per seed
  --stage choose  merge the select files and choose a setting per budget: the mean validation Spearman over
                  layouts and seeds, the simplest setting within 0.002 of the best, adopted only when it beats
                  the plain read by more than 0.002; a budget without validation runs takes the choice of the
                  nearest larger budget
  --stage test    the chosen settings on the 200 test strategies of every layout, with the record subsets and
                  generators of train_reader.py, saved as preds_playread-mt<tag>_s<seed>.pt

    python experiments/overcooked/memory_tuning.py --stage select --seeds 0
    python experiments/overcooked/memory_tuning.py --stage choose --budgets 1,2,4,8
    python experiments/overcooked/memory_tuning.py --stage test --budgets 8,4,2,1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from playread.data.overcooked import LAYOUTS_USED, MemoryTuning, load_data, predict_scores, spearman_rows
from playread.models.overcooked import build_reader
from playread.utils import setup

TIE_BAND = 0.002


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["select", "choose", "test"])
    p.add_argument("--seeds", default="0,1,2", help="training seeds of the readers")
    p.add_argument("--budgets", default="4,8")
    p.add_argument("--layouts", default=",".join(LAYOUTS_USED))
    p.add_argument("--M", type=int, default=16, help="games per strategy and partner")
    p.add_argument("--grid", default="0:0,50:0.01,150:0.01,150:0.03", help="steps:lr pairs (select)")
    p.add_argument("--stride", type=int, default=5, help="steps between memory moments (select)")
    p.add_argument("--block", type=int, default=0, help="hide a block of this many steps instead of a game (select)")
    p.add_argument("--trust_region", type=float, default=0.0, help="bound on each value's move, x its norm (select)")
    p.add_argument("--pred_tag", default="", help="suffix of the prediction files (test)")
    p.add_argument("--data_dir", default="results/overcooked/p2")
    p.add_argument("--out_dir", default="", help="default: --data_dir")
    p.add_argument("--select_file", default="", help="default: <out_dir>/memory_tuning_select.json")
    p.add_argument("--choice_file", default="", help="default: <out_dir>/memory_tuning_choice.json")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def setting_name(steps: int, lr: float, stride: int = 5, block: int = 0, trust_region: float = 0.0) -> str:
    name = f"{steps}_lr{lr}"
    name += "" if stride == 5 else f"_s{stride}"
    name += "" if block == 0 else f"_b{block}"
    return name + ("" if trust_region == 0 else f"_tr{trust_region}")


def parse_setting(name: str) -> dict:
    steps, rest = name.split("_lr")
    lr, *flags = rest.split("_")

    def flag(prefix: str, default, cast):
        return next((cast(f[len(prefix) :]) for f in flags if f.startswith(prefix)), default)

    return {
        "steps": int(steps),
        "lr": float(lr),
        "stride": flag("s", 5, int),
        "block": flag("b", 0, int),
        "tr": flag("tr", 0.0, float),
    }


def tuning_of(choice: dict) -> MemoryTuning:
    return MemoryTuning(choice["steps"], choice["lr"], choice["stride"], choice["block"], choice["tr"])


def load_reader(path: str, device: str) -> torch.nn.Module:
    reader = build_reader("playread").to(device)
    reader.load_state_dict(torch.load(path, map_location=device))
    reader.eval()
    for p in reader.parameters():
        p.requires_grad_(False)
    return reader


def choose(results: dict, seeds: list[int], layouts: list[str], budgets: list[int], log) -> dict:
    """The setting adopted at each budget, with the table it was chosen from."""
    names = sorted({key.split("_steps", 1)[1] for key in results})
    choice = {}
    for k in budgets:
        table = {}
        for name in names:
            vals = [
                results[key]
                for s in seeds
                for layout in layouts
                if (key := f"s{s}_{layout}_k{k}_steps{name}") in results
            ]
            if len(vals) == len(seeds) * len(layouts):
                table[name] = float(np.mean(vals))
        plain = [name for name in table if name.startswith("0_lr0.0")]  # the plain read, at any spacing or block
        if not plain:
            continue
        untuned, top = max(table[name] for name in plain), max(table.values())

        def simplicity(name: str) -> tuple:  # among ties, the gentlest setting
            s = parse_setting(name)
            return s["lr"], s["steps"], -s["stride"], s["block"]

        best = min([name for name, v in table.items() if v >= top - TIE_BAND], key=simplicity)
        pick = best if table[best] > untuned + TIE_BAND else max(plain, key=table.get)
        choice[str(k)] = {**parse_setting(pick), "criterion": table[pick], "untuned": untuned, "table": table}
        log.info(f"  k={k}: " + "  ".join(f"{name} {v:.4f}" for name, v in table.items()) + f"   -> chosen {pick}")
    for k in budgets:
        if str(k) not in choice:
            larger = [q for q in choice if int(q) > k and "borrowed_from" not in choice[q]]
            near = min(larger or list(choice), key=lambda q: abs(int(q) - k))
            choice[str(k)] = dict(choice[near], borrowed_from=int(near))
            log.info(f"  k={k}: no validation runs, takes the choice of k={near}")
    return choice


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    out_dir = a.out_dir or a.data_dir
    select_file = a.select_file or os.path.join(out_dir, "memory_tuning_select.json")
    choice_file = a.choice_file or os.path.join(out_dir, "memory_tuning_choice.json")
    seeds = [int(x) for x in a.seeds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    layouts = a.layouts.split(",")

    if a.stage == "choose":
        results = {}
        for s in seeds:
            base = select_file.replace(".json", f"_s{s}.json")
            for path in [base, *sorted(glob.glob(select_file.replace(".json", f"_*_s{s}.json")))]:
                with open(path) as f:
                    results.update(json.load(f))
        choice = choose(results, seeds, layouts, budgets, log)
        with open(choice_file, "w") as f:
            json.dump(choice, f, indent=1)
        log.info("saved %s", choice_file)
        return

    data = load_data(a.data_dir, layouts, a.device)
    if a.stage == "select":
        grid = [(int(x), float(y)) for x, y in (pair.split(":") for pair in a.grid.split(","))]
        for s in seeds:
            path = select_file.replace(".json", f"_s{s}.json")
            results = {}
            if os.path.exists(path):
                with open(path) as f:
                    results = json.load(f)
            reader = load_reader(os.path.join(a.data_dir, f"reader_playread_s{s}.pt"), a.device)
            for k in budgets:
                for layout in layouts:
                    split = data.splits[layout]
                    for steps, lr in grid:
                        key = f"s{s}_{layout}_k{k}_steps" + setting_name(steps, lr, a.stride, a.block, a.trust_region)
                        if key in results:
                            continue
                        tuning = MemoryTuning(steps, lr, a.stride, a.block, a.trust_region)
                        start = time.time()
                        pred = predict_scores(reader, data, layout, split.val, k, a.M, a.device, seed=s, tuning=tuning)
                        results[key] = float(np.nanmean(spearman_rows(pred, split.val_truth.mean(-1))))
                        log.info(f"{key}: validation Spearman {results[key]:.4f}  ({time.time() - start:.0f}s)")
                        with open(path, "w") as f:
                            json.dump(results, f, indent=1)
        log.info("select done")
        return

    with open(choice_file) as f:
        choice = json.load(f)
    log.info(
        "test stage with "
        + ", ".join(f"k={k}: steps {choice[str(k)]['steps']} lr {choice[str(k)]['lr']}" for k in budgets)
    )
    for s in seeds:
        path = os.path.join(out_dir, f"preds_playread-mt{a.pred_tag}_s{s}.pt")
        preds = torch.load(path, weights_only=False) if os.path.exists(path) else {}
        reader = load_reader(os.path.join(a.data_dir, f"reader_playread_s{s}.pt"), a.device)
        for k in budgets:
            for layout in layouts:
                if (layout, k) in preds:
                    continue
                split, start = data.splits[layout], time.time()
                tuning = tuning_of(choice[str(k)])
                preds[(layout, k)] = predict_scores(
                    reader, data, layout, split.test, k, a.M, a.device, seed=s, tuning=tuning
                )
                torch.save(preds, path)
                rho = float(np.nanmean(spearman_rows(preds[(layout, k)], split.truth.mean(-1))))
                log.info(f"s{s} {layout} k={k}: test Spearman {rho:.4f}  ({time.time() - start:.0f}s)")
    log.info("test done")


if __name__ == "__main__":
    main()
