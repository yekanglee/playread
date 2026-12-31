"""Records far longer than in training: PlayRead against the context-window reader.

Both readers are trained on records of 1 to 18 episodes. This scores their checkpoints on records of up to
6 x --episodes_per_probe episodes of the same 200 test strategies. PlayRead keeps one moment every five steps,
so its memory grows with the record. The context-window reader holds at most 1024 recorded steps, so with R
episodes each contributes 1024 / R steps and the rest is dropped (contextwindow4096 widens the window at test
time only). Reported per budget and condition: Spearman, MAE, read and play time, and what the reader carries
per strategy.

    python experiments/hill/long_record.py --budgets 18,36,72
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from functools import partial

import numpy as np
import torch

from playread.data.hill import Record, build_hill_data
from playread.evaluation.metrics import by_group, spearman
from playread.evaluation.results import load_truth
from playread.evaluation.rollout import payoff_table
from playread.models.context_window import ContextWindowReader
from playread.models.playread import PlayRead, repeat_memory
from playread.strategies.hill import PROBE_NAMES
from playread.training.memory_tuning import context_window_prompt
from playread.utils import setup

PROMPT_SEED = 4242
CHECKPOINTS = {
    "playread": "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.ckpt",
    "context_window": "checkpoints/hill/context_window_d128_l6_x4500_ep300_dag2b0.5_ts{seed}.ckpt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes_per_probe", type=int, default=12)
    p.add_argument("--budgets", default="18,36,72", help="multiples of the six probes")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--readers", default="playread,context_window", help="playread, context_window, contextwindow4096")
    p.add_argument("--long_window", type=int, default=4096, help="prompt of contextwindow4096, at test time")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--playread_checkpoint", default=CHECKPOINTS["playread"])
    p.add_argument("--context_window_checkpoint", default=CHECKPOINTS["context_window"])
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="results/hill/long_record.json")
    p.add_argument("--pred_dir", default="results/hill/long_record")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def spread_record(records: Record, rows: Sequence[int], k: int, seed: int) -> Record:
    """k episodes per row spread evenly over the six probes, k / 6 random episodes of each."""
    n_probes = len(PROBE_NAMES)
    per_probe = records["state"].shape[1] // n_probes
    assert k % n_probes == 0, "budgets are multiples of the six probes"
    rng = np.random.default_rng(seed)
    cols = torch.tensor(
        [[p * per_probe + int(j) for p in range(n_probes) for j in rng.permutation(per_probe)[: k // n_probes]]
         for _ in rows]
    )  # fmt: skip
    return {
        key: torch.stack([records[key][r][cols[i]] for i, r in enumerate(rows)])
        for key in ("state", "action", "opp_action")
    }


def load_reader(kind: str, seed: int, a: argparse.Namespace) -> torch.nn.Module:
    if kind == "playread":
        model, path = PlayRead(keys="flat", window=1, d=128, dk=64, layers=4), a.playread_checkpoint
    else:
        max_steps = 1024 if kind == "context_window" else a.long_window
        model, path = ContextWindowReader(d=128, layers=6, heads=4, max_steps=max_steps), a.context_window_checkpoint
    model.load_state_dict(torch.load(path.format(seed=seed), map_location=a.device))
    model.to(a.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def main() -> None:
    a = parse_args()
    log = setup()
    data = build_hill_data(episodes_per_probe=a.episodes_per_probe, device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    families = data.test_families
    opponents = [data.population[i]["params"] for i in data.pool]
    n_test = len(data.test_rows)
    budgets = [int(x) for x in a.budgets.split(",")]
    assert max(budgets) <= data.records["state"].shape[1], "budget above the recorded episodes"
    os.makedirs(a.pred_dir, exist_ok=True)
    out = {}
    for kind in a.readers.split(","):
        for seed in map(int, a.seeds.split(",")):
            model = load_reader(kind, seed, a)
            for k in budgets:
                rec = spread_record(data.records, data.test_rows, k, a.subset_seed + k)
                sync(a.device)
                start = time.time()
                with torch.no_grad():
                    if kind == "playread":
                        key_parts, values = model.memory(
                            *(rec[x].to(a.device) for x in ("state", "action", "opp_action"))
                        )
                        carried, items = sum(x.numel() for x in key_parts) + values.numel(), values.shape[1]
                        memory = repeat_memory((key_parts, values), a.n_starts)
                        make = partial(model.player, memory)
                    else:
                        cache = context_window_prompt(model, rec, a.device, PROMPT_SEED + k)
                        carried, items = sum(x.numel() + y.numel() for x, y in cache), cache[0][0].shape[2]
                        make = partial(model.player, cache)
                sync(a.device)
                read_seconds = time.time() - start
                for c in map(int, a.conditions.split(",")):
                    start = time.time()
                    with torch.no_grad():
                        pred = payoff_table(make, n_test, opponents, c, a.n_starts, device=a.device)
                    play_seconds = time.time() - start
                    rows = spearman(pred.numpy(), truth[c].numpy())
                    rho, mae = float(np.nanmean(rows)), float((pred - truth[c]).abs().mean())
                    by_family = {f: float(v[0]) for f, v in by_group(rows, families).items()}
                    torch.save(pred, f"{a.pred_dir}/pred_{kind}_ts{seed}_k{k}_c{c}.pt")
                    out.setdefault(f"{kind}_k{k}_c{c}", []).append(
                        dict(seed=seed, spearman=rho, mae=mae, read_s=read_seconds, play_s=play_seconds,
                             items=int(items),
                             carried_floats=int(carried / n_test), family=by_family)
                    )  # fmt: skip
                    log.info("%s ts%d k=%d condition %d: Spearman %.4f MAE %.4f, %d items, %.0fk floats per strategy",
                             kind, seed, k, c, rho, mae, items, carried / n_test / 1000)  # fmt: skip
                with open(a.out, "w") as f:
                    json.dump(out, f, indent=1)
    log.info("means over seeds")
    for key in sorted(out):
        v = out[key]
        log.info("  %-28s Spearman %.4f  MAE %.4f  %d items, %.0fk floats", key, np.mean([x["spearman"] for x in v]),
                 np.mean([x["mae"] for x in v]), v[0]["items"], v[0]["carried_floats"] / 1000)  # fmt: skip
    log.info("saved %s", a.out)


if __name__ == "__main__":
    main()
