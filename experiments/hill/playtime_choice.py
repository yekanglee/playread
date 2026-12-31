"""How an inferred policy is played, chosen on validation strategies only.

Two play-time choices were fixed by hand: whether the inferred policy samples its action or plays its mean,
and, for PlayRead, how densely moments are laid over the record at read time. This scores every option with
the Table 1 checkpoints on the validation strategies of make_validation.py, for PlayRead and the
context-window reader alike. Criterion, declared before the runs: the mean Spearman over k in {1, 18} and
conditions 4 and 8, then over the three training seeds.

    python experiments/hill/playtime_choice.py
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import torch

from playread.data.hill import build_hill_data, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.rollout import payoff_table
from playread.models.context_window import ContextWindowReader
from playread.models.playread import PlayRead, repeat_memory
from playread.training.memory_tuning import context_window_prompt
from playread.utils import setup

CHECKPOINTS = {
    "playread": "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.ckpt",
    "context_window": "checkpoints/hill/context_window_d128_l6_x4500_ep300_dag2b0.5_ts{seed}.ckpt",
}
PROMPT_SEED = 4242


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readers", default="playread,context_window")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--budgets", default="1,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--strides", default="5,2", help="PlayRead: steps between moments at read time")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--playread_checkpoint", default=CHECKPOINTS["playread"])
    p.add_argument("--context_window_checkpoint", default=CHECKPOINTS["context_window"])
    p.add_argument("--validation", default="results/hill/validation.pt")
    p.add_argument("--out", default="results/hill/playtime_choice.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_reader(kind: str, seed: int, a: argparse.Namespace) -> torch.nn.Module:
    if kind == "playread":
        model, path = PlayRead(keys="flat", window=1, d=128, dk=64, layers=4), a.playread_checkpoint
    else:
        model, path = ContextWindowReader(d=128, layers=6, heads=4, max_steps=1024), a.context_window_checkpoint
    model.load_state_dict(torch.load(path.format(seed=seed), map_location=a.device))
    model.to(a.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def criterion(out: dict, seeds: list[int], budgets: list[int], conditions: list[int]) -> dict[str, float]:
    result = {}
    for name in sorted({key.rsplit("_ts", 1)[0] for key in out if "_ts" in key}):
        per_seed = []
        for s in seeds:
            v = [out.get(f"{name}_ts{s}_k{k}_c{c}", {}).get("spearman") for k in budgets for c in conditions]
            if all(x is not None for x in v):
                per_seed.append(np.mean(v))
        if per_seed:
            result[name] = float(np.mean(per_seed))
    return result


def main() -> None:
    a = parse_args()
    log = setup()
    data = build_hill_data(device=a.device)
    validation = torch.load(a.validation)
    records, n = validation["records"], validation["records"]["state"].shape[0]
    opponents = [data.population[i]["params"] for i in data.pool]
    seeds = [int(x) for x in a.seeds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    out = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            out = json.load(f)
    for kind in a.readers.split(","):
        for s in seeds:
            model = load_reader(kind, s, a)
            strides = [int(x) for x in a.strides.split(",")] if kind == "playread" else [0]
            for k in budgets:
                rec = sample_record(records, range(n), k, a.subset_seed + k)
                for stride in strides:
                    for deterministic in (False, True):
                        name = f"{kind}_{'mean' if deterministic else 'sampled'}"
                        if kind == "playread":
                            name += f"_stride{stride}"
                        if all(f"{name}_ts{s}_k{k}_c{c}" in out for c in conditions):
                            continue
                        with torch.no_grad():
                            if kind == "playread":
                                model.stride = stride
                                read = model.memory(*(rec[x].to(a.device) for x in ("state", "action", "opp_action")))
                                make = partial(model.player, repeat_memory(read, a.n_starts), deterministic)
                            else:
                                cache = context_window_prompt(model, rec, a.device, PROMPT_SEED + k)
                                make = partial(model.player, cache, deterministic)
                            for c in conditions:
                                torch.manual_seed(3900 + 100 * s + 10 * k + c)
                                pred = payoff_table(make, n, opponents, c, a.n_starts, device=a.device)
                                truth = validation["truth"][c]
                                rho = float(np.nanmean(spearman(pred.numpy(), truth.numpy())))
                                out[f"{name}_ts{s}_k{k}_c{c}"] = dict(
                                    spearman=rho, mae=float((pred - truth).abs().mean())
                                )
                                log.info("%s ts%d k=%d condition %d: validation Spearman %.4f", name, s, k, c, rho)
                                with open(a.out, "w") as f:
                                    json.dump(out, f, indent=1)
            if kind == "playread":
                model.stride = 5
    for name, value in criterion(out, seeds, budgets, conditions).items():
        log.info("  %-28s %.4f", name, value)
    log.info("saved %s", a.out)


if __name__ == "__main__":
    main()
