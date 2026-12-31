"""The language models re-scored against a two-match truth.

The first truth is one match of the model against each of the 215 non-probe library strategies; a second,
independent match (<tag>_rep1, seed 1) gives a two-match truth and, from the two halves, the reliability of
the truth itself. The reader's per-opponent predictions come from the memory-tuning test; the count table
is read from the model's six probe matches and played exactly against each opponent's full-record table.

    python experiments/ipd/llm_second_truth.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from playread.baselines.ipd import cell_counts, count_table, read_count_table
from playread.data.ipd import LANGUAGE_MODELS, load_library, load_matches
from playread.evaluation.ipd import spearman
from playread.games.ipd import play_tables
from playread.strategies.ipd import PROBES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", default="results/ipd/memory_tuning_test.json")
    p.add_argument("--tags", default=",".join(LANGUAGE_MODELS))
    p.add_argument("--library", default="results/axelrod_sequences.npz")
    p.add_argument("--models", default="results/llm_ipd")
    p.add_argument("--result", default="results/ipd/llm_second_truth.json")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    lib = load_library(a.library)
    n_lib, index = len(lib.names), lib.index
    coop, visits, opened = cell_counts(lib.A.numpy(), lib.B.numpy())
    full = []  # each library strategy's count table from all its matches but the one against itself
    for k in range(n_lib):
        oth = [j for j in range(n_lib) if j != k]
        full.append((count_table(coop[k, oth].sum(0), visits[k, oth].sum(0)), float(np.mean(opened[k, oth]))))
    P = json.loads(Path(a.predictions).read_text())
    readers = sorted({key.rsplit("_", 1)[0] for key in P if key.startswith("llm_") and key.endswith("_plain")})
    out = {}
    for tag in a.tags.split(","):
        if not os.path.exists(os.path.join(a.models, f"{tag}_rep1", "matches.npz")):
            print(f"{tag}: no second truth yet")
            continue
        m0, m1 = load_matches(a.models, tag), load_matches(a.models, f"{tag}_rep1")
        on0, on1 = [str(x) for x in m0["opp"]], [str(x) for x in m1["opp"]]
        oth = [o for o in on0 if o in index and o not in PROBES]
        t0 = np.array([m0["llm_score"][on0.index(o)] for o in oth], float)
        t1 = np.array([m1["llm_score"][on1.index(o)] for o in oth], float)
        t2 = (t0 + t1) / 2
        me = np.stack([m0["llm_defect"][on0.index(p)] for p in PROBES])
        op = np.stack([m0["opp_defect"][on0.index(p)] for p in PROBES])
        table, opening = read_count_table(me, op)
        count_pred = np.asarray(
            play_tables(table, opening, [full[index[o]][0] for o in oth], [full[index[o]][1] for o in oth])[0], float
        )
        row = dict(
            n=len(oth),
            truth_halves=float(spearman(t0, t1)),
            count=dict(t1=float(spearman(count_pred, t0)), t2=float(spearman(count_pred, t2))),
        )
        for var in ("plain", "tuned"):
            r1, r2 = [], []
            for rd in readers:
                pr = P.get(f"{rd}_{var}_pred", {}).get(tag)
                if pr is None or len(pr) != len(oth):
                    continue
                r1.append(spearman(np.array(pr, float), t0))
                r2.append(spearman(np.array(pr, float), t2))
            row[var] = dict(t1=float(np.mean(r1)), t2=float(np.mean(r2)), n_readers=len(r1))
        out[tag] = row
        one = " ".join(f"{v} {row[v]['t1']:.3f}" for v in ("plain", "tuned", "count"))
        two = " ".join(f"{v} {row[v]['t2']:.3f}" for v in ("plain", "tuned", "count"))
        print(f"{tag:13s} opponents {len(oth)}  halves agree {row['truth_halves']:.3f} | one match: {one} | two: {two}")
    Path(a.result).write_text(json.dumps(out, indent=1))
    print(f"saved {a.result}")


if __name__ == "__main__":
    main()
