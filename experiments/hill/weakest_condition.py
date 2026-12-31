"""The weakest condition of every held-out strategy, found by playing its inferred policy (Figure 4b, Table 9).

For each of the 200 held-out strategies and each of the 9 conditions, the mean margin against the
100-strategy pool: predicted from a method's stored prediction matrices (the matches its inferred policy
played), true from the 32-start ground truth. No training and no play here. Per strategy: Spearman across
the conditions, top-1 of the weakest condition (also up to the wind mirror), its regret, the same on the
held-out conditions, the weakest (opponent, condition) pair among 900, and the strongest condition.

References: the outcome embedding with a pairwise readout and Blade-Chest predict one matrix for every
condition, so their profile is constant (Spearman undefined, top-1 at chance, regret its expectation). The
best constant condition is the one most often weakest among the test strategies, chosen with their truth.
The ceiling plays the original strategies through the same 8-start estimator.

A method's predictions for all nine conditions are read from <stem>.pt. Conditions scored into separate files
(--conditions 0,6 --out <stem>_sits06.pt, --conditions 1,2,3,5,7 --out <stem>_sits12357.pt) are merged in.

    python experiments/hill/weakest_condition.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from playread.data.hill import population
from playread.evaluation.results import load_truth
from playread.evaluation.weakest_condition import (
    bootstrap_interval,
    constant_references,
    mirror_twins,
    summarize,
)
from playread.games.hill import CONDITIONS, HELDOUT_CONDITIONS

# (label, result-file stem, prediction key); {seed}, {ts} ("" or "_ts<seed>") and {k} are filled in.
METHODS = (
    ("PlayRead (II)", "playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}",
     "flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}@k{k}"),
    ("ANP reader (II)", "anp_d256x2_x4500_dag_ts{seed}", "anp_d256x2_x4500_dag_ts{seed}@k{k}"),
    ("CNP reader (II)", "cnp_d512x3_x4500_dag_ts{seed}", "cnp_d512x3_x4500_dag_ts{seed}@k{k}"),
    ("pooled in-context embedding (II)", "set_encoder_d256x2_x4500_dag_ts{seed}",
     "set_encoder_d256x2_x4500_dag_ts{seed}@k{k}"),
    ("behavioral cloning", "bc_seed0{ts}", "bc-fair@k{k}"),
)  # fmt: skip
CONSTANT_METHODS = (
    ("embedding + pairwise readout", "embedding_x4500_ts{seed}", "embedding_x4500_ts{seed}@k{k}", (1, 18), (0, 1, 2)),
    ("Blade-Chest, 40% own results", "blade_chest_x4500", "blade_chest_x4500@40%", (0,), (0,)),
)
CONDITION_FILES = ("", "_sits06", "_sits12357")  # suffixes of a method's result files
CEILING = ("ceiling", "ceiling@M8_r{seed}")
SEEDS = (0, 1, 2)
BUDGETS = (1, 18)
PAIRED_KEYS = (
    "all_rho", "all_top1", "all_regret", "ho_top1_mirror", "ho_regret", "pair_regret",
    "all_s_top1", "all_s_regret", "ho_s_regret",
)  # fmt: skip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/hill", help="folder of the stored prediction files")
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--seed", type=int, default=0, help="population and split")
    p.add_argument("--out", default="results/hill/weakest_condition")
    return p.parse_args()


class Predictions:
    """Prediction matrices [n_test, n_conditions, n_pool] from stored result files, cached by file."""

    def __init__(self, folder: str, n_conditions: int):
        self.folder, self.n_conditions, self.cache = folder, n_conditions, {}

    def load(self, path: str) -> dict:
        if path not in self.cache:
            self.cache[path] = torch.load(path, weights_only=False) if os.path.exists(path) else {}
        return self.cache[path]

    def matrix(self, stem: str, key: str) -> tuple[np.ndarray | None, list]:
        """The stacked predictions of `key` and the files used, or None and the conditions found."""
        base = os.path.join(self.folder, stem)
        found = {}
        for path in [base + suffix + ".pt" for suffix in CONDITION_FILES]:
            entry = self.load(path).get(key, {})
            for c, cell in entry.items():
                if isinstance(c, int):
                    found[c] = (cell["pred"].numpy(), path)
        if sorted(found) != list(range(self.n_conditions)):
            return None, sorted(found)
        return np.stack([found[c][0] for c in sorted(found)], 1), sorted({found[c][1] for c in found})


def fmt(r: dict, key: str, d: int = 3) -> str:
    v = r[key]
    s = f"{v['mean']:.{d}f} [{v['ci'][0]:.{d}f},{v['ci'][1]:.{d}f}]"
    return s + (f" sd {v['seed_sd']:.{d}f}" if r["n_seeds"] > 1 else "")


def main() -> None:
    a = parse_args()
    lines = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    _, train, test = population(seed=a.seed)
    truth = load_truth(a.truth, test, train[:100])
    every = list(range(len(CONDITIONS)))
    heldout = sorted(HELDOUT_CONDITIONS)
    true = torch.stack([truth[c] for c in every], 1).numpy()  # [n_test, conditions, pool]
    true_mean = true.mean(2)
    twin = mirror_twins(CONDITIONS)
    preds = Predictions(a.results, len(every))

    results = []
    for label, stem, key in METHODS:
        for k in BUDGETS:
            mats, files, used = [], [], []
            for s in SEEDS:
                ts = "" if s == 0 else f"_ts{s}"
                P, f = preds.matrix(stem.format(seed=s, ts=ts), key.format(seed=s, ts=ts, k=k))
                if P is None:
                    log(f"  ({label} seed {s} k={k}: conditions present {f}, skipped)")
                    continue
                mats.append(P)
                files += f
                used.append(s)
            if mats:
                r = summarize(label, k, mats, true, heldout, twin)
                r.update(files=files, seeds=used)
                results.append(r)
    stem, key = CEILING
    mats = []
    for s in SEEDS:
        entry = preds.load(os.path.join(a.results, stem + ".pt")).get(key.format(seed=s), {})
        if all(c in entry for c in every):
            mats.append(np.stack([entry[c]["pred"].numpy() for c in every], 1))
    if mats:
        r = summarize("ceiling (true strategies, M=8 estimator)", 0, mats, true, heldout, twin)
        r.update(files=[os.path.join(a.results, stem + ".pt")], seeds=list(range(len(mats))))
        results.append(r)
    refs = {
        "all": constant_references(true_mean, every, twin),
        "heldout": constant_references(true_mean, heldout, twin),
    }

    log("Weakest condition per held-out strategy, from its inferred policy's predicted mean margin against the pool")
    log(f"truth: {a.truth} (conditions {every}); {true.shape[0]} test strategies and {true.shape[2]} pool opponents")
    log(
        f"true mean margin across conditions: per-strategy range (max - min) mean "
        f"{float((true_mean.max(1) - true_mean.min(1)).mean()):.3f}; true weakest condition counts "
        f"{refs['all']['counts']}; among held-out {refs['heldout']['counts']}"
    )
    for scope, tag in (("all 9 conditions", "all"), ("held-out conditions 0, 6, 8", "ho")):
        ref = refs["all" if tag == "all" else "heldout"]
        log(f"\n== {scope}: mean over 200 strategies [95% bootstrap CI over strategies] sd over seeds")
        log(
            f"{'method':<42}{'k':>3}{'seeds':>7}  {'(a) Spearman':<30}{'(b) top-1':<30}"
            f"{'top-1 up to mirror':<30}{'(c) regret':<30}"
        )
        for r in results:
            log(
                f"{r['label']:<42}{r['k']:>3}{','.join(map(str, r['seeds'])):>7}  {fmt(r, tag + '_rho'):<30}"
                f"{fmt(r, tag + '_top1'):<30}{fmt(r, tag + '_top1_mirror'):<30}{fmt(r, tag + '_regret'):<30}"
            )
        log(
            f"{'constant prediction (embedding+readout, Blade-Chest)':<52}  {'undefined':<30}"
            f"{ref['uniform_top1']:<30.3f}{ref['mirror_chance']:<30.3f}{ref['uniform_regret']:.3f} "
            f"[{ref['uniform_regret_ci'][0]:.3f},{ref['uniform_regret_ci'][1]:.3f}]"
        )
        log(
            f"{'best constant condition c' + str(ref['best_const']) + ' (chosen with test truth)':<52}  "
            f"{'undefined':<30}{ref['best_const_top1']:<30.3f}{ref['best_const_mirror']:<30.3f}"
            f"{ref['best_const_regret']:.3f}"
        )
    for scope, tag in (("all 9 conditions", "all"), ("held-out conditions 0, 6, 8", "ho")):
        ref = refs["all" if tag == "all" else "heldout"]["strong"]
        log(
            f"\n== STRONGEST condition, {scope}: true strongest counts {ref['counts']}; "
            f"regret = true max - true margin at the predicted strongest"
        )
        log(f"{'method':<42}{'k':>3}{'seeds':>7}  {'top-1':<30}{'top-1 up to mirror':<30}{'regret':<30}")
        for r in results:
            log(
                f"{r['label']:<42}{r['k']:>3}{','.join(map(str, r['seeds'])):>7}  {fmt(r, tag + '_s_top1'):<30}"
                f"{fmt(r, tag + '_s_top1_mirror'):<30}{fmt(r, tag + '_s_regret'):<30}"
            )
        log(
            f"{'constant prediction (embedding+readout, Blade-Chest)':<52}  {1 / (9 if tag == 'all' else 3):<30.3f}"
            f"{ref['mirror_chance']:<30.3f}{ref['uniform_regret']:.3f} "
            f"[{ref['uniform_regret_ci'][0]:.3f},{ref['uniform_regret_ci'][1]:.3f}]"
        )
        log(
            f"{'best constant condition c' + str(ref['best_const']) + ' (chosen with test truth)':<52}  "
            f"{ref['best_const_top1']:<30.3f}{ref['best_const_mirror']:<30.3f}{ref['best_const_regret']:.3f}"
        )

    log(
        "\n== weakest (opponent, condition) pair among 900: top-1 (chance 1/900), regret, and how many pairs are "
        "truly weaker than the chosen one"
    )
    for r in results:
        log(
            f"{r['label']:<42}{r['k']:>3}  top-1 {fmt(r, 'pair_top1')}  regret {fmt(r, 'pair_regret')}  "
            f"rank {fmt(r, 'pair_rank', 1)}"
        )

    # A condition-independent prediction names one weakest opponent for every condition, so the condition
    # is a uniform guess: expected regret = mean over conditions of the true margin against that opponent
    # minus the true minimum over all pairs.
    log(
        "\n== the same pair-level measure for predictions that cannot vary with the condition "
        "(condition drawn uniformly)"
    )
    ref_pairs = []
    n, n_pool = true.shape[0], true.shape[2]
    flat = true.reshape(n, -1)
    for label, stem, key, budgets, seeds in CONSTANT_METHODS:
        for k in budgets:
            regrets, top1s = [], []
            for s in seeds:
                path = os.path.join(a.results, stem.format(seed=s) + ".pt")
                P = preds.load(path)[key.format(seed=s, k=k)][4]["pred"].numpy()  # the same at every condition
                j = P.argmin(1)
                regrets.append(true[np.arange(n), :, j].mean(1) - flat.min(1))
                top1s.append(
                    np.array([np.mean([flat[i].argmin() == c * n_pool + j[i] for c in every]) for i in range(n)])
                )
            rr = np.mean(regrets, 0)
            ci = bootstrap_interval(rr, np.random.default_rng(0))
            ref_pairs.append(
                dict(
                    label=label,
                    k=k,
                    regret=float(rr.mean()),
                    ci=[float(c) for c in ci],
                    top1=float(np.mean(top1s)),
                    n_seeds=len(seeds),
                )
            )
            log(
                f"{label:<42}{k:>3}  top-1 {np.mean(top1s):.3f}  regret {rr.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}]  "
                f"({len(seeds)} seed(s))"
            )

    log("\n== paired differences, PlayRead (II) minus the other method: mean over strategies [95% paired bootstrap CI]")
    paired = []
    for k in BUDGETS:
        ours = next((r for r in results if r["label"] == "PlayRead (II)" and r["k"] == k), None)
        if ours is None:
            continue
        for r in results:
            if r["label"] == "PlayRead (II)" or r["k"] != k:
                continue
            cells = []
            for key in PAIRED_KEYS:
                d = ours["_ps"][key] - r["_ps"][key]
                ci = bootstrap_interval(d, np.random.default_rng(1))
                cells.append(f"{key} {np.nanmean(d):+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
                paired.append(
                    dict(k=k, other=r["label"], metric=key, diff=float(np.nanmean(d)), ci=[float(c) for c in ci])
                )
            log(f"k={k:<3} vs {r['label']:<38} " + "  ".join(cells))

    log("\nsource files: " + "; ".join(sorted({f for r in results for f in r["files"]})))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    torch.save(
        dict(results=results, refs=refs, ref_pairs=ref_pairs, paired=paired, true_mean_margin=true_mean), a.out + ".pt"
    )


if __name__ == "__main__":
    main()
