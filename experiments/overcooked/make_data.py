"""Build the data of one Overcooked layout: strategies, split, records, targets, truth and outcome labels.

Reads the PPO populations <root>/ppo_<layout>.pt (seeds 0-7) and <root>/ppo_<layout>_p2.pt (seeds 8-23)
and the human proxies <root>/p2/bc2_<layout>.pt, and writes <out_dir>/data_<layout>.pt.

    python experiments/overcooked/make_data.py --layout cramped_room
"""

from __future__ import annotations

import argparse
import os

import torch

from playread.data.overcooked import LAYOUTS_USED, build_layout_data
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", required=True, choices=LAYOUTS_USED)
    p.add_argument("--root", default="results/overcooked", help="where the populations are")
    p.add_argument("--out_dir", default="results/overcooked/p2")
    p.add_argument("--M", type=int, default=32, help="games per pair in each truth table")
    p.add_argument("--n_labels", type=int, default=128, help="random partners per training strategy")
    p.add_argument("--label_games", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    out = os.path.join(a.out_dir, f"data_{a.layout}.pt")
    if os.path.exists(out):
        log.info("%s exists", out)
        return
    ppo = [os.path.join(a.root, f"ppo_{a.layout}.pt"), os.path.join(a.root, f"ppo_{a.layout}_p2.pt")]
    proxies = os.path.join(a.root, "p2", f"bc2_{a.layout}.pt")
    data = build_layout_data(a.layout, ppo, proxies, a.device, a.M, a.n_labels, a.label_games)
    os.makedirs(a.out_dir, exist_ok=True)
    torch.save(data, out)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
