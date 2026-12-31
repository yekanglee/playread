"""Compare the live language-model matches with the frozen predictions.

The prediction file is checked against its recorded sha256 first. Every live run present is read, so the
script works on partial results.

  (1) replay: does the served model reproduce its recorded probe moves?
  (2) model against model: live score per round of the row model against the column model, against the
      reader's prediction (sampled, the registered primary; greedy secondary) and the count table
  (3) written opponents: live margin (opponent minus model, per round) of each deployed table against its
      predicted margin, and against the best margin any library strategy took from the model
  (4) self-consistency: the same model and opponent, two repeats on one server

Writes <out>/llm_live_score.npz (Figure 8, the live margins of Table 17).

    python experiments/ipd/llm_score.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live", default="results/llm_ipd/live")
    p.add_argument("--predictions", default="results/ipd/llm_predictions.npz")
    p.add_argument("--out", default="results/ipd")
    return p.parse_args()


def main() -> None:
    a = parse_args()

    def load(d):
        f = os.path.join(a.live, d, "matches.npz")
        return np.load(f, allow_pickle=True) if os.path.exists(f) else None

    def parse_fail(d, tag):
        f = os.path.join(a.live, d, f"raw_{tag}.jsonl")
        if not os.path.exists(f):
            return None, None
        rows = [json.loads(x) for x in Path(f).read_text().splitlines()]
        return len(rows), sum(not r["ok"] for r in rows)

    print(f"live scoring {time.strftime('%Y-%m-%d %H:%M:%S')}")
    want = Path(a.predictions.replace(".npz", ".sha256")).read_text().split()[0]
    got = hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest()
    E = np.load(a.predictions, allow_pickle=True)
    tags = [str(t) for t in E["tags"]]
    n = len(tags)
    created = sorted(str(load(d)["created"]) for d in os.listdir(a.live) if load(d) is not None)
    print(
        f"  predictions sha256 {got[:16]}... matches the recorded one: {got == want}; predictions created "
        f"{E['created']}, first live file created {created[0] if created else '-'}"
    )
    if got != want:
        raise SystemExit("the prediction file changed after it was frozen")

    print("\n(1) replay of the six probe matches (greedy decoding, as recorded)")
    for t in tags:
        R = load(f"replay_{t}")
        if R is None:
            print(f"  {t:<13} not run")
            continue
        per = ", ".join(f"{o} {x:.3f}" for o, x in zip(R["opp"], R["agree"]))
        print(
            f"  {t:<13} move agreement mean {R['agree'].mean():.3f}, min {R['agree'].min():.3f} ({per}); first "
            f"divergence {[int(x) for x in R['first_div']]}; calls {int(R['calls_a'])}, unparseable {int(R['fail_a'])}"
        )

    L = np.full((n, n), np.nan)
    same, fails = {}, {}
    for i, ta in enumerate(tags):
        for j in range(i, n):
            tb = tags[j]
            d = f"pair_{ta}_vs_{tb}"
            M = load(d)
            if M is None:
                continue
            if i == j:
                L[i, i] = float(np.mean(np.r_[M["a_score"], M["b_score"]]))
            else:
                L[i, j], L[j, i] = float(M["a_score"].mean()), float(M["b_score"].mean())
            same[(ta, tb)] = bool(
                len(M["rep"]) > 1
                and (M["a_defect"][0] == M["a_defect"][1]).all()
                and (M["b_defect"][0] == M["b_defect"][1]).all()
            )
            for t in {ta, tb}:
                fails[(d, t)] = parse_fail(d, t)
    P, Pg, C = E["pred_sampled"].mean(0), E["pred_greedy"].mean(0), E["pred_count"]
    have = ~np.isnan(L)
    print(
        f"\n(2) model against model: {int(have.sum())} of {n * n} directed cells played "
        f"({len(same)} of {n * (n + 1) // 2} pair files)"
    )
    tot_c = sum(c for c, f in fails.values() if c)
    tot_f = sum(f for c, f in fails.values() if c)
    print(
        f"  requests in pair files {tot_c}, unparseable after the retry {tot_f}; the two repeats are move-identical "
        f"in {sum(same.values())} of {len(same)} pair files"
    )
    print("  live score per round of the row model against the column model (mean of two repeats)")
    print("  " + " " * 13 + "".join(f"{t:>13}" for t in tags))
    for i, t in enumerate(tags):
        print(f"  {t:<13}" + "".join(f"{L[i, j]:13.3f}" if have[i, j] else f"{'-':>13}" for j in range(n)))

    def stats(X, mask):
        x, y = X[mask], L[mask]
        spread = len(x) > 2 and x.std() > 0 and y.std() > 0
        return (
            float(np.abs(x - y).mean()),
            float(pearsonr(x, y)[0]) if spread else float("nan"),
            float(spearmanr(x, y)[0]) if spread else float("nan"),
        )

    if have.sum() >= 3:
        res = {}
        for name, mask in (("all played cells", have), ("off-diagonal", have & ~np.eye(n, dtype=bool))):
            print(f"\n  {name} ({int(mask.sum())} cells)      MAE   Pearson  Spearman")
            for label, X in (("reader, sampled (primary)", P), ("reader, greedy", Pg), ("count table", C)):
                s = res[(name, label)] = stats(X, mask)
                print(f"    {label:<27} {s[0]:6.3f}  {s[1]:7.3f}  {s[2]:8.3f}")
        count_mae = res[("all played cells", "count table")][0]
        per = np.array([np.abs(E["pred_sampled"][r][have] - L[have]).mean() for r in range(E["pred_sampled"].shape[0])])
        print(
            f"  MAE of the {len(per)} single readers (sampled): mean {per.mean():.3f}, range [{per.min():.3f}, "
            f"{per.max():.3f}]; readers below the count table's {count_mae:.3f}: {int((per < count_mae).sum())}"
        )
        d = (np.abs(P - L) - np.abs(C - L))[have]
        rng = np.random.default_rng(0)
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
        print(
            f"  |reader - live| minus |count - live| per cell: mean {d.mean():+.3f}, 95% bootstrap over cells "
            f"[{np.quantile(boot, 0.025):+.3f}, {np.quantile(boot, 0.975):+.3f}]; reader closer in "
            f"{int((d < 0).sum())}, count closer in {int((d > 0).sum())}, equal in {int((d == 0).sum())} "
            "(cells are not independent)"
        )
        print("\n  per played pair: live A/B, reader A/B, count A/B")
        for i, ta in enumerate(tags):
            for j in range(i, n):
                if have[i, j]:
                    print(
                        f"    {ta:<13} vs {tags[j]:<13} live {L[i, j]:.3f}/{L[j, i]:.3f}   reader "
                        f"{P[i, j]:.3f}/{P[j, i]:.3f}   count {C[i, j]:.3f}/{C[j, i]:.3f}"
                    )

    print("\n(3) written opponents: margin per round of the table over the model (live = mean of two repeats)")
    written = []
    for t in tags:
        T = load(f"tables_{t}")
        best = E[f"bestpub_{t}"]
        if T is None:
            print(f"  {t:<13} not run")
            continue
        opp = [str(o) for o in T["opp"]]
        print(
            f"  {t:<13} best library opponent in the records: {best[0]} {float(best[1]):+.3f}; unparseable "
            f"{int(T['fail_a'])} of {int(T['calls_a'])}"
        )
        for q in range(int(E[f"deploy_{t}_n"])):
            nm = int(E[f"deploy_{t}_{q}_n_mem"])
            idx = [k for k, o in enumerate(opp) if o == f"w{q}_m{nm}"]
            live = float(np.mean(T["b_score"][idx] - T["a_score"][idx]))
            seeds = [int(s) for s in E[f"deploy_{t}_{q}_seeds"]]
            pm, lo, hi = (float(E[f"deploy_{t}_{q}_pred_{k}"]) for k in ("mean", "min", "max"))
            reps_same = bool(len(idx) > 1 and all((T["a_defect"][idx[0]] == T["a_defect"][k]).all() for k in idx))
            written.append(
                dict(
                    tag=t,
                    q=q,
                    n_mem=nm,
                    seeds=seeds,
                    pred=pm,
                    lo=lo,
                    hi=hi,
                    live=live,
                    bestpub=float(best[1]),
                    reps_same=reps_same,
                )
            )
            inside = "inside" if lo - 1e-9 <= live <= hi + 1e-9 else "outside"
            print(
                f"    memory-{nm} seeds {seeds}: predicted {pm:+.3f} [{lo:+.3f}, {hi:+.3f}]  live {live:+.3f}  "
                f"{inside} the readers' range; repeats identical {reps_same}; model cooperation "
                f"{1 - T['a_defect'][idx].mean():.2f}"
            )
        for nm in (1, 2):
            rs = [r for r in written if r["tag"] == t and r["n_mem"] == nm]
            if rs:
                w = np.array([len(r["seeds"]) for r in rs], float)
                print(
                    f"    memory-{nm}, weighted over the training seeds: predicted "
                    f"{np.average([r['pred'] for r in rs], weights=w):+.3f}, live "
                    f"{np.average([r['live'] for r in rs], weights=w):+.3f}"
                )
    if len(written) >= 3:
        pr, lv = np.array([r["pred"] for r in written]), np.array([r["live"] for r in written])
        inside = sum(r["lo"] - 1e-9 <= r["live"] <= r["hi"] + 1e-9 for r in written)
        print(
            f"\n  over {len(written)} deployed tables: MAE predicted vs live {np.abs(pr - lv).mean():.3f}, Spearman "
            f"{spearmanr(pr, lv)[0]:.3f}, Pearson {pearsonr(pr, lv)[0]:.3f}; live inside the readers' range for "
            f"{inside} of {len(written)}"
        )
        for t in dict.fromkeys(r["tag"] for r in written):
            rs = [r for r in written if r["tag"] == t]
            best = max(rs, key=lambda r: r["live"])
            print(
                f"    {t:<13} best live written margin {best['live']:+.3f} (memory-{best['n_mem']}), best library "
                f"{rs[0]['bestpub']:+.3f}; MAE predicted vs live over its {len(rs)} tables "
                f"{np.mean([abs(r['pred'] - r['live']) for r in rs]):.3f}"
            )

    print("\n(4) self-consistency: the same model, the same deterministic opponent (or pair), two repeats")
    for t in tags:
        agree, identical, total = [], 0, 0
        for d in sorted(os.listdir(a.live)):
            M = load(d)
            if M is None or str(M["mode"]) == "replay":
                continue
            for side, key in (("a", "tag_a"), ("b", "tag_b")):
                if str(M[key]) != t or (side == "b" and str(M["mode"]) != "pair"):
                    continue
                X, opp = M[f"{side}_defect"], [str(o) for o in M["opp"]]
                for o in dict.fromkeys(opp):
                    idx = [k for k, x in enumerate(opp) if x == o]
                    if len(idx) == 2:
                        agree.append(float((X[idx[0]] == X[idx[1]]).mean()))
                        identical += int((X[idx[0]] == X[idx[1]]).all())
                        total += 1
        if total:
            print(
                f"  {t:<13} {total} repeat pairs, move-identical {identical}, "
                f"mean move agreement {np.mean(agree):.3f}, min {np.min(agree):.3f}"
            )

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "llm_live_score.npz")
    np.savez(
        path,
        tags=np.array(tags),
        live=L,
        pred_sampled=P,
        pred_greedy=Pg,
        pred_count=C,
        written=np.array([json.dumps(r) for r in written]),
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    print(f"\n  saved {path}")


if __name__ == "__main__":
    main()
