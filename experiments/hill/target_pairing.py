"""What the training targets must contain: the pairing variants of train_playread.py against the default.

The default pairs every target episode with an opponent the record does not contain, under an independently
drawn training condition. train_playread.py --paired_targets draws each target from a condition the record
contains (and restricts interactive imitation to those conditions); with --targets replay the targets are
replays of the recorded matches. This script compares the stored result files of the variant runs with the
default runs: seed means and paired differences over the 200 test strategies (variant minus default, mean
over the seeds both have, 95 percent bootstrap interval over strategies). It also replays the default's
sampling stream to count how often a target's condition is absent from the record it is paired with.

    python experiments/hill/target_pairing.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from playread.data.hill import covering_conditions
from playread.games.hill import STANDARD_CONDITION, TRAIN_CONDITIONS
from playread.strategies.hill import PROBE_NAMES

BUDGETS, CONDITIONS = (1, 6, 18), (4, 8)
RECORD_SIZES = (1, 2, 3, 6, 12, 18)
SETTINGS = [  # label, default run name (without _ts), variant run name, training seeds
    ("500 strategies, plain", "flat-L1_x0_d128_l4_ep300", "flat-L1_x0_d128_l4_ep300_samecond", (0, 1, 2)),
    ("500 strategies, interactive imitation", "flat-L1_x0_d128_l4_ep300_dag4b0.5",
     "flat-L1_x0_d128_l4_ep300_dag4b0.5_samecond", (0, 1, 2)),
    ("5000 strategies, interactive imitation", "flat-L1_x4500_d128_l4_ep300_dag2b0.5",
     "flat-L1_x4500_d128_l4_ep300_dag2b0.5_samecond", (0,)),
    ("500 strategies, plain, replay targets (same probe and situation)", "flat-L1_x0_d128_l4_ep300",
     "flat-L1_x0_d128_l4_ep300_sameopp", (0, 1, 2)),
    ("500 strategies, plain, training seeds 0-4 (extension: seeds 3-4 added)", "flat-L1_x0_d128_l4_ep300",
     "flat-L1_x0_d128_l4_ep300_samecond", (0, 1, 2, 3, 4)),
]  # fmt: skip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results/hill")
    p.add_argument("--prefix", default="playread_", help="result files are <results_dir>/<prefix><run>_ts<s>.pt")
    p.add_argument("--out", default="results/hill/target_pairing.txt")
    return p.parse_args()


class Runs:
    def __init__(self, results_dir: str, prefix: str):
        self.results_dir, self.prefix = results_dir, prefix

    def load(self, run: str, ts: int, k: int, c: int, metric: str, deterministic: bool = False) -> np.ndarray | None:
        path = f"{self.results_dir}/{self.prefix}{run}_ts{ts}.pt"
        if not os.path.exists(path):
            return None
        res = torch.load(path, weights_only=False)
        key = f"{run}_ts{ts}@k{k}" + ("-det" if deterministic else "")
        return np.asarray(res[key][c][metric], float) if key in res and c in res[key] else None


def bootstrap(x, n: int = 10000, seed: int = 0) -> tuple[float, float, float, int]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(x)


def compare(runs: Runs, label: str, default: str, variant: str, seeds, deterministic: bool = False, out=print):
    out(f"\n=== {label}{'  [mean actions]' if deterministic else ''} ===")
    avail = [ts for ts in seeds
             if all(runs.load(r, ts, 18, 8, "spearman", deterministic) is not None
                    for r in (default, variant))]  # fmt: skip
    if not avail:
        out("  (no complete pair of runs yet)")
        return None
    out(f"  seeds with both runs complete: {avail}")
    summary = {}
    for metric in ("spearman", "mae"):
        out(
            f"  {metric:8s} |  k | cond         | default mean (per seed)                 "
            "| variant mean (per seed)                 "
            "| paired diff var-def [95% CI over strategies]  (per-seed diffs)"
        )
        for k in BUDGETS:
            for c in CONDITIONS:
                d = [runs.load(default, ts, k, c, metric, deterministic) for ts in avail]
                v = [runs.load(variant, ts, k, c, metric, deterministic) for ts in avail]
                if any(x is None for x in d + v):
                    continue
                dm, vm = [np.nanmean(x) for x in d], [np.nanmean(x) for x in v]
                diff = np.nanmean(np.stack([b - a for a, b in zip(d, v)]), 0)  # per test strategy, mean over seeds
                m, lo, hi, n = bootstrap(diff)
                per_seed = [np.nanmean(b - a) for a, b in zip(d, v)]
                t_seed = (np.mean(per_seed) / (np.std(per_seed, ddof=1) / np.sqrt(len(per_seed)))
                          if len(per_seed) > 1 else np.nan)  # fmt: skip
                tag = "e4 recorded" if c == STANDARD_CONDITION else "e8 held-out"
                sd = lambda xs: f"{np.mean(xs):.3f}+-{np.std(xs, ddof=1) if len(xs) > 1 else 0:.3f}"  # noqa: E731
                out(
                    f"  {metric:8s} | {k:2d} | {tag:12s} | {sd(dm)} ({', '.join(f'{x:.3f}' for x in dm)}) "
                    f"| {sd(vm)} ({', '.join(f'{x:.3f}' for x in vm)}) "
                    f"| {m:+.3f} [{lo:+.3f}, {hi:+.3f}] n={n}  ({', '.join(f'{x:+.3f}' for x in per_seed)}; "
                    f"seed-level t={t_seed:+.1f}, df={len(per_seed) - 1})"
                )
                summary[(metric, k, c)] = dict(default=dm, variant=vm, diff=diff, ci=(m, lo, hi), per_seed=per_seed)
        for k in BUDGETS:  # is the change larger in the unseen condition than in the seen one?
            if (metric, k, 4) in summary and (metric, k, 8) in summary:
                m, lo, hi, n = bootstrap(summary[(metric, k, 8)]["diff"] - summary[(metric, k, 4)]["diff"])
                out(f"  {metric:8s} | {k:2d} | (e8 diff) - (e4 diff) = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return summary


def default_overlap(seed: int = 0, n_extra: int = 0, epochs: int = 300, batch_size: int = 32, n_targets: int = 6,
                    interactive: bool = False, copies: int = 4, train_seeds=(0, 1, 2)):  # fmt: skip
    """Replays the default run's sampling stream (train_imitation's generator) and target conditions, and counts
    target episodes and interactive matches whose condition is absent from the record they are paired with."""
    episodes, per_probe = len(PROBE_NAMES) * 3, 3
    record_condition = np.array(
        [TRAIN_CONDITIONS[(r // per_probe + r % per_probe) % len(TRAIN_CONDITIONS)] for r in range(episodes)]
    )
    n_train, n_rows = 500, 700
    target_condition = np.array(covering_conditions(n_rows, list(range(n_train)), 8, seed, cover=()))
    rows = n_train + n_extra
    by_k = {k: [0, 0] for k in RECORD_SIZES}
    matches = {k: [0, 0] for k in RECORD_SIZES}
    for ts in train_seeds:
        g = torch.Generator().manual_seed(ts)
        for _ in range(epochs):
            torch.randperm(rows, generator=g)
            for b0 in range(0, rows, batch_size):
                B = min(batch_size, rows - b0)
                k = int(RECORD_SIZES[int(torch.randint(len(RECORD_SIZES), (1,), generator=g))])
                cols = torch.randperm(episodes, generator=g)[:k].numpy()
                targets = torch.randperm(8, generator=g)[:n_targets].numpy()
                present = set(record_condition[cols].tolist())
                by_k[k][0] += sum(c not in present for c in target_condition[targets])
                by_k[k][1] += len(targets)
                if interactive:
                    c = TRAIN_CONDITIONS[int(torch.randint(len(TRAIN_CONDITIONS), (1,), generator=g))]
                    torch.randint(rows, (B * copies,), generator=g)
                    matches[k][0] += c not in present
                    matches[k][1] += 1
    return target_condition, by_k, matches


def main() -> None:
    a = parse_args()
    lines = []

    def out(s: str) -> None:
        print(s)
        lines.append(s)

    targets, by_k, matches = default_overlap(interactive=True)
    out(
        "Default targets (500 strategies, population seed 0): the 8 target rounds are in conditions "
        f"{targets.tolist()}."
    )
    share = lambda d: "  ".join(f"k={k}: {x / max(n, 1):.3f}" for k, (x, n) in d.items())  # noqa: E731
    total = lambda d: sum(v[0] for v in d.values()) / sum(v[1] for v in d.values())  # noqa: E731
    out(
        "Share of default target episodes whose condition is absent from the record they are paired with, by record "
        "size k (replayed sampling of training seeds 0-2, 300 epochs, interactive draws in the stream):"
    )
    out(f"  {share(by_k)}  | all: {total(by_k):.3f}")
    out("Share of default interactive matches in a condition absent from the record:")
    out(f"  {share(matches)}  | all: {total(matches):.3f}")
    runs = Runs(a.results_dir, a.prefix)
    for label, default, variant, seeds in SETTINGS:
        compare(runs, label, default, variant, seeds, out=out)
        if "plain" in label:
            compare(runs, label, default, variant, seeds, deterministic=True, out=out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
