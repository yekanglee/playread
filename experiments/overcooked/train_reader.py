"""Train one reader across the Overcooked layouts and predict every held-out strategy's team score.

Every reader is trained by the same loop on the same data (playread.data.overcooked.train_reader). Each
held-out strategy is then read from 1, 2, 4 and 8 recorded games and played against every pool partner.
Readers "trained as published" (Table 13) use --no_interactive.

    python experiments/overcooked/train_reader.py --method playread --seed 0

Writes <out_dir>/reader_<name>.pt and preds_<name>.pt (predictions keyed by (layout, k)). Training resumes
from <out_dir>/reader_<name>.pt.partial and predictions already in the file are kept; an existing reader
checkpoint is loaded instead of training.
"""

from __future__ import annotations

import argparse
import os
import time

import torch

from playread.data.overcooked import LAYOUTS_USED, load_data, predict_scores, train_reader
from playread.models.overcooked import READERS, build_reader
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=READERS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layouts", default=",".join(LAYOUTS_USED))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--no_interactive", action="store_true", help="imitation on recorded games only")
    p.add_argument("--interactive_chunk", type=int, default=512, help="strategies per interactive rollout batch")
    p.add_argument("--budgets", default="1,2,8,4", help="recorded games read per held-out strategy")
    p.add_argument("--M", type=int, default=16, help="games per strategy and partner")
    p.add_argument("--tag", default="", help="suffix of the run name")
    p.add_argument("--data_dir", default="results/overcooked/p2")
    p.add_argument("--out_dir", default="", help="default: --data_dir")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    out_dir = a.out_dir or a.data_dir
    os.makedirs(out_dir, exist_ok=True)
    name = f"{a.method}{'_nodag' if a.no_interactive else ''}{a.tag}_s{a.seed}"
    checkpoint = os.path.join(out_dir, f"reader_{name}.pt")
    preds_path = os.path.join(out_dir, f"preds_{name}.pt")

    data = load_data(a.data_dir, a.layouts.split(","), a.device)
    torch.manual_seed(5000 + a.seed)
    reader = build_reader(a.method).to(a.device)
    n_params = sum(p.numel() for p in reader.parameters())
    log.info(f"{name}: {n_params:,} parameters, {len(data.train)} training strategies over {len(data.layouts)} layouts")
    if os.path.exists(checkpoint):
        reader.load_state_dict(torch.load(checkpoint, map_location=a.device))
        reader.eval()
        log.info("loaded %s", checkpoint)
    else:
        train_reader(reader, data, a.device, epochs=a.epochs, interactive=not a.no_interactive, seed=a.seed,
                     checkpoint=checkpoint, interactive_chunk=a.interactive_chunk)  # fmt: skip

    preds = torch.load(preds_path, weights_only=False) if os.path.exists(preds_path) else {}
    for k in map(int, a.budgets.split(",")):
        for layout in data.layouts:
            if (layout, k) in preds:
                continue
            start = time.time()
            test = data.splits[layout].test
            preds[(layout, k)] = predict_scores(reader, data, layout, test, k, a.M, a.device, seed=a.seed)
            torch.save(preds, preds_path)
            log.info(f"predicted {layout} k={k}: {tuple(preds[(layout, k)].shape)} in {time.time() - start:.0f}s")
    log.info("done")


if __name__ == "__main__":
    main()
