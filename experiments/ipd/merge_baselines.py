"""Merge the per-fold baseline runs into the table and the file behind Figure 5c.

The library row averages over held-out strategies, a language model over the fold models. PlayRead and
the count table are read from their own result files: PlayRead from the memory-tuning test, the count
table of the language models from the second-truth file (its one-match column, the truth every row here
is scored against) and its library value from the reader scores.

    python experiments/ipd/merge_baselines.py --tag main_ts0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

NAMES = {"anp": "ANP reader", "embed": "embedding + readout", "prior": "no-read prior"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main_ts0", help="merges <out>/baselines_<tag>_f*.json")
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--memory_tuning", default="results/ipd/memory_tuning_test.json")
    p.add_argument("--second_truth", default="results/ipd/llm_second_truth.json")
    p.add_argument("--reader_scores", default="results/ipd/scores_steps8k_ts0.npz", help="its count-table column")
    p.add_argument("--result", default="", help="default <out>/baselines_merged.json")
    return p.parse_args()


def reference(a) -> dict:
    mt = json.loads(Path(a.memory_tuning).read_text())
    st = json.loads(Path(a.second_truth).read_text())
    z = np.load(a.reader_scores, allow_pickle=True)
    out = {}
    for name, suffix in (("\\ours (memory tuned)", "_tuned"), ("\\ours (plain read)", "_plain")):
        keys = [k for k in mt if k.startswith("llm_") and k.endswith(suffix)]
        lib = [np.mean(list(mt[k].values())) for k in mt if k.startswith("lib_") and k.endswith(suffix)]
        out[name] = dict(library=float(np.mean(lib)), per={t: float(np.mean([mt[k][t] for k in keys])) for t in st})
    out["count table"] = dict(
        library=float(np.nanmean(z["rho_count"])), per={t: float(st[t]["count"]["t1"]) for t in st}
    )
    return out


def main() -> None:
    a = parse_args()
    files = sorted(glob.glob(os.path.join(a.out, f"baselines_{a.tag}_f*.json")))
    if not files:
        raise SystemExit(f"no per-fold files for tag {a.tag}")
    methods, used, lib, llm = [], None, {}, {}
    for path in files:
        d = json.loads(Path(path).read_text())
        used = d["used"]
        for m in [k for k in d if isinstance(d[k], dict) and "lib_per" in d[k]]:
            if m not in methods:
                methods.append(m)
                lib[m] = []
                llm[m] = {t: [] for t in used}
            lib[m] += [x for x in d[m]["lib_per"] if x is not None]
            for row in d[m]["llm"].values():
                for t in used:
                    llm[m][t].append(row[t])
    ref = reference(a)
    print(f"{len(files)} fold files: {[os.path.basename(f) for f in files]}\n")
    header = f"{'method':22s} {'library':>8s}  " + "  ".join(f"{t:>12s}" for t in used)
    print(header)
    print("-" * len(header))
    for name, r in ref.items():
        print(f"{name:22s} {r['library']:8.3f}  " + "  ".join(f"{r['per'][t]:12.3f}" for t in used))
    out = {}
    for m in methods:
        row = dict(
            library=float(np.nanmean(lib[m])),
            n_strategies=len(lib[m]),
            per={t: float(np.mean(llm[m][t])) for t in used},
            per_sd={t: float(np.std(llm[m][t], ddof=1)) if len(llm[m][t]) > 1 else 0.0 for t in used},
        )
        out[m] = row
        print(f"{NAMES.get(m, m):22s} {row['library']:8.3f}  " + "  ".join(f"{row['per'][t]:12.3f}" for t in used))
    out["reference"], out["models"], out["folds"] = ref, used, len(files)
    result = a.result or os.path.join(a.out, "baselines_merged.json")
    Path(result).write_text(json.dumps(out, indent=1))
    print(f"\nsaved {result}")


if __name__ == "__main__":
    main()
