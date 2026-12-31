"""Which episode the record holds: every one-episode record scored separately.

Every record in the hill game comes from six probe opponents, and a one-episode budget takes one at random.
This reads each probe's episode alone with the Table 1 readers (three training seeds, no memory tuning) and
scores it, so the cost of the random draw is visible. The summary reports the random draw, the best single
probe for every strategy and the best probe per strategy, both chosen on one training seed and scored on
another over the six ordered pairs, as well as the same-seed choice, the mean of each probe and how often
each probe is best.

    python experiments/hill/probe_choice.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from functools import partial

import numpy as np
import torch

from playread.data.hill import build_hill_data
from playread.evaluation.metrics import spearman
from playread.evaluation.results import load_truth
from playread.evaluation.rollout import payoff_table
from playread.models.playread import PlayRead, repeat_memory
from playread.strategies.hill import PROBE_NAMES
from playread.utils import setup

CHECKPOINT = "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--probes", default="", help="subset of probe indices to play (default all six)")
    p.add_argument("--repeat", type=int, default=0, help="which recorded episode of each probe")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="results/hill/probe_choice.json")
    p.add_argument("--pred_dir", default="results/hill/probe_choice")
    p.add_argument("--summary_only", action="store_true", help="summarize --out without playing")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_playread(path: str, device: str) -> PlayRead:
    model = PlayRead(keys="flat", window=1, d=128, dk=64, layers=4).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def summarize(out: dict, seeds: list[int], conditions: list[int]) -> dict:
    """Headroom of choosing the one-episode record, from per-strategy Spearman of every probe."""
    n_probes = len(PROBE_NAMES)
    summary = {}
    for c in conditions:
        if any(f"ts{s}_probe{p}_c{c}" not in out for s in seeds for p in range(n_probes)):
            continue
        score = {s: np.array([out[f"ts{s}_probe{p}_c{c}"]["per_strategy"] for p in range(n_probes)]) for s in seeds}
        cols = np.arange(score[seeds[0]].shape[1])
        per_strategy, fixed = [], []
        for s, t in itertools.permutations(seeds, 2):
            pick = np.nanargmax(np.where(np.isnan(score[s]), -np.inf, score[s]), 0)
            per_strategy.append(np.nanmean(score[t][pick, cols]))
            fixed.append(np.nanmean(score[t][int(np.nanargmax(np.nanmean(score[s], 1)))]))
        first = score[seeds[0]]
        best_of_first = np.nanargmax(np.where(np.isnan(first), -np.inf, first), 0)
        summary[c] = dict(
            random=float(np.mean([np.nanmean(score[s]) for s in seeds])),
            best_fixed_probe=float(np.mean(fixed)),
            best_probe_per_strategy=float(np.mean(per_strategy)),
            best_probe_per_strategy_same_seed=float(np.mean([np.nanmean(np.nanmax(score[s], 0)) for s in seeds])),
            worst_probe_per_strategy_same_seed=float(np.mean([np.nanmean(np.nanmin(score[s], 0)) for s in seeds])),
            probe_mean={
                PROBE_NAMES[p]: float(np.mean([np.nanmean(score[s][p]) for s in seeds])) for p in range(n_probes)
            },
            best_share_first_seed={PROBE_NAMES[p]: float(np.mean(best_of_first == p)) for p in range(n_probes)},
        )  # fmt: skip
    return summary


def main() -> None:
    a = parse_args()
    log = setup()
    seeds = [int(x) for x in a.seeds.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    out = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            out = json.load(f)
    if not a.summary_only:
        data = build_hill_data(device=a.device)
        truth = load_truth(a.truth, data.test, data.pool)
        opponents = [data.population[i]["params"] for i in data.pool]
        n_test, per_probe = len(data.test_rows), data.records["state"].shape[1] // len(PROBE_NAMES)
        probes = [int(x) for x in a.probes.split(",")] if a.probes else range(len(PROBE_NAMES))
        os.makedirs(a.pred_dir, exist_ok=True)
        for s in seeds:
            model = load_playread(a.checkpoint.format(seed=s), a.device)
            for p in probes:
                col = p * per_probe + a.repeat
                rec = {k: torch.stack([data.records[k][r][col][None] for r in data.test_rows])
                       for k in ("state", "action", "opp_action")}  # fmt: skip
                with torch.no_grad():
                    memory = repeat_memory(
                        model.memory(*(rec[x].to(a.device) for x in ("state", "action", "opp_action"))), a.n_starts
                    )
                for c in conditions:
                    key = f"ts{s}_probe{p}_c{c}"
                    if key in out:
                        continue
                    torch.manual_seed(7000 + 100 * s + 10 * p + c)
                    with torch.no_grad():
                        pred = payoff_table(partial(model.player, memory), n_test, opponents, c, a.n_starts,
                                            device=a.device)  # fmt: skip
                    rows = spearman(pred.numpy(), truth[c].numpy())
                    out[key] = dict(per_strategy=[float(x) for x in rows], mean=float(np.nanmean(rows)))
                    torch.save(pred, f"{a.pred_dir}/pred_{key}.pt")
                    log.info("%s (%s): Spearman %.4f", key, PROBE_NAMES[p], out[key]["mean"])
                    with open(a.out, "w") as f:
                        json.dump(out, f, indent=1)
    summary = summarize(out, seeds, conditions)
    for c, v in summary.items():
        log.info("condition %d: random draw %.4f, best fixed probe %.4f, best probe per strategy %.4f "
                 "(chosen on one seed, scored on another); same seed %.4f", c, v["random"], v["best_fixed_probe"],
                 v["best_probe_per_strategy"], v["best_probe_per_strategy_same_seed"])  # fmt: skip
        log.info("  probe means %s", {k: round(x, 3) for k, x in v["probe_mean"].items()})
        log.info(
            "  best per strategy, seed %d: %s",
            seeds[0],
            {k: round(x, 3) for k, x in v["best_share_first_seed"].items()},
        )
    out["summary"] = {str(c): v for c, v in summary.items()}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    log.info("saved %s", a.out)


if __name__ == "__main__":
    main()
