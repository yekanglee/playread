"""Frozen predictions for the live language-model matches, computed before any live match is played.

(1) Model against model. Every ordered pair of the six models, and each model against itself, is predicted
    by playing the inferred policies of both against each other, each read from that model's six probe
    matches by the 15 readers (5 folds x 3 training seeds). Both sides sample their moves over --samples
    plays; greedy play is kept as secondary. Baseline: each model's count table from the same probe
    matches, played table against table exactly.
(2) Written opponents. For each model and training seed, the best memory-one and memory-two table found
    against the sampling policy (write_opponents.py), with its predicted margin against the five readers
    of that seed, deduplicated per model. Also the best margin any library strategy took from the model in
    the recorded matches.

Writes <out>/llm_predictions.npz, its sha256 next to it, and a log on stdout (Figure 8, Table 17 margins).

    python experiments/ipd/llm_predict.py
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

from playread.baselines.ipd import read_count_table
from playread.data.ipd import LANGUAGE_MODELS, load_matches
from playread.games.ipd import TURNS, mean_scores, play, play_tables
from playread.models.ipd import IPDReader, IPDReaderPlayer
from playread.strategies.ipd import PROBES
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--models", default="results/llm_ipd")
    p.add_argument("--reader", default="checkpoints/ipd/reader_steps8k_ts{seed}_fold{fold}.pt")
    p.add_argument("--written", default="results/ipd/written_steps8k_ts{seed}.npz")
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    seeds = [int(x) for x in a.seeds.split(",")]
    log.info("args %s  probes %s  turns %d", vars(a), PROBES, TURNS)

    rec = {}
    for tag in LANGUAGE_MODELS:
        m = load_matches(a.models, tag)
        names = [str(x) for x in m["opp"]]
        me = np.stack([m["llm_defect"][names.index(p)] for p in PROBES]).astype(np.int8)
        op = np.stack([m["opp_defect"][names.index(p)] for p in PROBES]).astype(np.int8)
        assert me.shape == (len(PROBES), TURNS) and op.shape == (len(PROBES), TURNS)
        others = [o for o in names if o not in PROBES]
        margins = np.array([m["opp_score"][names.index(o)] - m["llm_score"][names.index(o)] for o in others])
        rec[tag] = dict(
            model=str(m["model"]), me=me, op=op, best_pub=(others[int(np.argmax(margins))], float(margins.max()))
        )
        log.info(
            "  %-13s %-38s cooperation in the probe matches %.3f; best library opponent in the records %s %+.3f",
            tag,
            rec[tag]["model"],
            1 - me.mean(),
            *rec[tag]["best_pub"],
        )

    nets = {}
    for s in seeds:
        for f in range(a.folds):
            net = IPDReader(d=128, enc_layers=2, dec_layers=3)
            net.load_state_dict(torch.load(a.reader.format(seed=s, fold=f), map_location="cpu"))
            nets[(s, f)] = net.eval()
    log.info("  loaded %d readers", len(nets))

    def memory_of(net, tag):
        r = rec[tag]
        return net.memory(
            torch.tensor(r["me"])[None].float(),
            torch.tensor(r["op"])[None].float(),
            torch.ones(1, len(PROBES), dtype=torch.bool),
        )

    n = len(LANGUAGE_MODELS)
    pred = {"sampled": np.zeros((len(nets), n, n)), "greedy": np.zeros((len(nets), n, n))}  # row model's score
    for ri, ((s, f), net) in enumerate(nets.items()):
        memories = {t: memory_of(net, t) for t in LANGUAGE_MODELS}
        for i, ti in enumerate(LANGUAGE_MODELS):
            for j, tj in enumerate(LANGUAGE_MODELS):
                for mode in ("sampled", "greedy"):
                    greedy = mode == "greedy"
                    reps = 1 if greedy else a.samples
                    g = torch.Generator().manual_seed(1000 * ri + 10 * i + j)
                    A, B = play(
                        IPDReaderPlayer(net, memories[ti], reps, greedy),
                        IPDReaderPlayer(net, memories[tj], reps, greedy),
                        reps,
                        generator=g,
                    )
                    pred[mode][ri, i, j] = float(mean_scores(A, B)[0].mean())
        log.info("  reader seed %d fold %d: done", s, f)

    tables = {t: read_count_table(rec[t]["me"], rec[t]["op"]) for t in LANGUAGE_MODELS}
    pred_count = np.zeros((n, n))
    for i, ti in enumerate(LANGUAGE_MODELS):
        pred_count[i], _ = play_tables(
            tables[ti][0],
            tables[ti][1],
            [tables[t][0] for t in LANGUAGE_MODELS],
            [tables[t][1] for t in LANGUAGE_MODELS],
            horizon=TURNS,
        )

    for label, P in (("reader, sampled, mean of the readers", pred["sampled"].mean(0)), ("count table", pred_count)):
        log.info("\n  predicted score per round of the row model against the column model (%s)", label)
        log.info("  " + " " * 13 + "".join(f"{t:>13}" for t in LANGUAGE_MODELS))
        for i, t in enumerate(LANGUAGE_MODELS):
            log.info(f"  {t:<13}" + "".join(f"{P[i, j]:13.3f}" for j in range(n)))

    deploy = {}
    for tag in LANGUAGE_MODELS:
        rows = []
        for s in seeds:
            W = np.load(a.written.format(seed=s), allow_pickle=True)
            for n_mem in (1, 2):
                key = f"{tag}_m{n_mem}_sampled"
                per = np.array([float(W[key + f"_fold{f}_sampled"][0]) for f in range(a.folds)])
                rows.append(
                    dict(
                        seed=s,
                        n_mem=n_mem,
                        table=W[key + "_tables"][0].astype(np.int64),
                        pred_mean=float(per.mean()),
                        pred_min=float(per.min()),
                        pred_max=float(per.max()),
                    )
                )
        unique = {}
        for r in rows:
            unique.setdefault((r["n_mem"], tuple(r["table"].tolist())), []).append(r)
        deploy[tag] = [
            dict(
                n_mem=k[0],
                table=np.array(k[1]),
                seeds=[r["seed"] for r in v],
                pred_mean=float(np.mean([r["pred_mean"] for r in v])),
                pred_min=float(min(r["pred_min"] for r in v)),
                pred_max=float(max(r["pred_max"] for r in v)),
            )
            for k, v in unique.items()
        ]
        log.info("\n  %s: %d distinct written opponents to deploy", tag, len(deploy[tag]))
        for d in deploy[tag]:
            log.info(
                "     memory-%d seeds %s predicted margin %+.3f [%+.3f, %+.3f]  table %s",
                d["n_mem"],
                d["seeds"],
                d["pred_mean"],
                d["pred_min"],
                d["pred_max"],
                d["table"].tolist(),
            )

    flat = {}
    for tag in LANGUAGE_MODELS:
        for q, d in enumerate(deploy[tag]):
            for k, v in d.items():
                flat[f"deploy_{tag}_{q}_{k}"] = np.asarray(v)
        flat[f"deploy_{tag}_n"] = len(deploy[tag])
        flat[f"bestpub_{tag}"] = np.array(rec[tag]["best_pub"], dtype=object)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "llm_predictions.npz")
    np.savez(
        path,
        tags=np.array(LANGUAGE_MODELS),
        models=np.array([rec[t]["model"] for t in LANGUAGE_MODELS]),
        pred_sampled=pred["sampled"],
        pred_greedy=pred["greedy"],
        pred_count=pred_count,
        readers=np.array([f"ts{s}_fold{f}" for (s, f) in nets]),
        samples=a.samples,
        probes=np.array(PROBES),
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        **flat,
    )
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with open(path.replace(".npz", ".sha256"), "w") as fh:
        fh.write(f"{digest}  {path}  {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log.info("\n  saved %s\n  sha256 %s", path, digest)


if __name__ == "__main__":
    main()
