"""PPO self-play agents on one Overcooked layout, many at once, with checkpoints along training.

The agents are seeds x entropy coefficients x shaping horizons, and every checkpoint of every agent is a
strategy of the population. The populations of the paper are

    python experiments/overcooked/train_ppo.py --layout cramped_room                          # seeds 0-7
    python experiments/overcooked/train_ppo.py --layout cramped_room --seeds 16 --seed0 8 --tag _p2

with --iters 400 for coordination_ring and forced_coordination (300 for the other layouts).

Writes <out_dir>/ppo_<layout><tag>.pt: specs, curve [iters, N] (self-play soups reward per game), ckpts
{iteration: [agent states]} and done once training has finished.
"""

from __future__ import annotations

import argparse
import os

import torch

from playread.games.overcooked.layouts import LAYOUTS
from playread.strategies.overcooked import PPOConfig, train_ppo_selfplay
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", required=True, choices=LAYOUTS)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed0", type=int, default=0, help="first agent seed")
    p.add_argument("--ents", default="0.01,0.05", help="entropy coefficients")
    p.add_argument("--shapes", default="40,120", help="iterations over which shaping falls to 0")
    p.add_argument("--games", type=int, default=64, help="self-play games per agent and iteration")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--checkpoint_every", type=int, default=25)
    p.add_argument("--tag", default="", help="suffix of the output file")
    p.add_argument("--out_dir", default="results/overcooked")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"ppo_{a.layout}{a.tag}.pt")
    if os.path.exists(out) and torch.load(out, weights_only=False).get("done"):
        log.info("%s exists", out)
        return
    ents, shapes = a.ents.split(","), a.shapes.split(",")
    specs = [
        {"seed": a.seed0 + s, "ent": float(e), "shape_iters": int(h)}
        for s in range(a.seeds)
        for e in ents
        for h in shapes
    ]
    log.info(f"{a.layout}: {len(specs)} agents, {a.iters} iterations x {a.games} games of 400 steps")
    result = {"specs": specs, "ckpts": {}, "layout": a.layout, "cfg": vars(a)}

    def on_checkpoint(it, bank, curve):
        result["ckpts"][it] = [bank.agent_state(i) for i in range(bank.n)]
        result["curve"] = curve
        torch.save(result, out)
        setting = [(sp["ent"], sp["shape_iters"]) for sp in specs]
        per_setting = ", ".join(
            f"ent{e}/sh{h} {curve[-1][[i for i, x in enumerate(setting) if x == (float(e), int(h))]].mean():.1f}"
            for e in ents
            for h in shapes
        )
        log.info(f"checkpoint {it}: self-play reward mean {curve[-1].mean():.1f}, per setting {per_setting}")

    config = PPOConfig(games=a.games, lr=a.lr)
    _, curve = train_ppo_selfplay(
        a.layout, specs, a.device, a.iters, config, seed=a.seed0, checkpoint_every=a.checkpoint_every,
        on_checkpoint=on_checkpoint,
    )  # fmt: skip
    result["curve"], result["done"] = curve, True
    torch.save(result, out)
    log.info("done")


if __name__ == "__main__":
    main()
