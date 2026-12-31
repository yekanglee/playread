"""The language-model results gathered for Figure 8 and Table 17, from saved files only.

models    Spearman across the 215 non-probe library strategies: the reader (training seeds x folds) and
          the count table; with the second truth present, the two-match numbers
pairs     the six models against one another: frozen predictions (reader, count table) against the live
          scores, error per ordered pair
written   written opponents: predicted margin against the live one, per deployed table

  python experiments/ipd/llm_analysis.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

NAMES = {
    "qwen3-8b": "Qwen3 8B",
    "qwen3-14b": "Qwen3 14B",
    "llama3.1-8b": "Llama 3.1 8B",
    "ministral-8b": "Ministral 8B",
    "gemma2-9b": "Gemma 2 9B",
    "glm4-9b": "GLM 4 9B",
}
NOT_REPLAYING = ("llama3.1-8b", "ministral-8b")  # models that do not reproduce their own records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reader_scores", default="results/ipd/scores_steps8k_ts{seed}.npz")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--live_score", default="results/ipd/llm_live_score.npz")
    p.add_argument("--second_truth", default="results/ipd/llm_second_truth.json")
    p.add_argument("--result", default="results/ipd/llm_analysis.json")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    out = dict(models={}, pairs={}, written=[])
    rows = {}
    for s in map(int, a.seeds.split(",")):
        z = np.load(a.reader_scores.format(seed=s), allow_pickle=True)
        for tag in map(str, z["llm_tags"]):
            rows.setdefault(tag, dict(reader=[], count=None))["reader"].append(
                float(np.mean(z[f"llm_rho_{tag}_sampled"]))
            )
        lib = rows.setdefault("library", dict(reader=[], count=None))
        lib["reader"].append(float(np.nanmean(z["rho_sampled"])))
        lib["count"], lib["ceiling"] = float(np.nanmean(z["rho_count"])), float(np.nanmean(z["ceiling"]))
    truth2 = json.loads(Path(a.second_truth).read_text()) if os.path.exists(a.second_truth) else {}
    for tag, r in rows.items():
        m = dict(
            name=NAMES.get(tag, "held-out library (221)"),
            reader=float(np.mean(r["reader"])),
            reader_sd=float(np.std(r["reader"])),
            count=r["count"],
        )
        if "ceiling" in r:
            m["ceiling"] = r["ceiling"]
        if tag in truth2:
            t2 = truth2[tag]
            m["reader_one_match"], m["count_one_match"] = m["reader"], t2["count"]["t1"]
            m["reader"] = t2["tuned"]["t2"] if tag != "llama3.1-8b" else t2["plain"]["t2"]
            m["count"], m["halves"] = t2["count"]["t2"], t2["truth_halves"]
        out["models"][tag] = m

    w = np.load(a.live_score, allow_pickle=True)
    tags = [str(t) for t in w["tags"]]
    live, ps, pc = w["live"], w["pred_sampled"], w["pred_count"]
    ok = ~np.isnan(live)
    out["pairs"] = dict(
        tags=tags,
        live=live.tolist(),
        reader=ps.tolist(),
        count=pc.tolist(),
        mae_reader=float(np.abs(ps - live)[ok].mean()),
        mae_count=float(np.abs(pc - live)[ok].mean()),
        spearman_reader=float(spearmanr(ps[ok], live[ok]).correlation),
        spearman_count=float(spearmanr(pc[ok], live[ok]).correlation),
        per_model_mae_reader={t: float(np.abs(ps[i] - live[i])[ok[i]].mean()) for i, t in enumerate(tags)},
        per_model_mae_count={t: float(np.abs(pc[i] - live[i])[ok[i]].mean()) for i, t in enumerate(tags)},
    )
    for s in w["written"]:
        d = json.loads(str(s))
        out["written"].append({k: d[k] for k in ("tag", "n_mem", "pred", "lo", "hi", "live", "bestpub", "reps_same")})
    pred = np.array([d["pred"] for d in out["written"]])
    obs = np.array([d["live"] for d in out["written"]])
    rep = np.array([d["tag"] not in NOT_REPLAYING for d in out["written"]])
    out["written_summary"] = dict(
        n=len(pred),
        mae_all=float(np.abs(pred - obs).mean()),
        mae_reproducible=float(np.abs(pred - obs)[rep].mean()),
        mae_other=float(np.abs(pred - obs)[~rep].mean()),
        n_reproducible=int(rep.sum()),
        spearman=float(spearmanr(pred, obs).correlation),
    )
    Path(a.result).write_text(json.dumps(out, indent=1))
    for r in out["models"].values():
        print(f"{r['name']:24s} reader {r['reader']:.3f} +- {r['reader_sd']:.3f}   count table {r['count']:.3f}")
    p = out["pairs"]
    print(
        f"pairs: MAE reader {p['mae_reader']:.3f}  count {p['mae_count']:.3f} | Spearman reader "
        f"{p['spearman_reader']:.3f}  count {p['spearman_count']:.3f}"
    )
    print("written:", out["written_summary"])
    print(f"saved {a.result}")


if __name__ == "__main__":
    main()
