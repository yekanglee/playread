"""Generate the Leduc strategies produced by equilibrium-finding algorithms (Tables 15 and 16).

CFR, CFR+, discounted and linear CFR run on 49 log-spaced checkpoints up to 4096 iterations, XFP on 41 up
to 1024, external- and outcome-sampling MCCFR with ten seeds on 17 checkpoints each, and exact best
responses are taken to ten pool opponents. Every policy object is converted to a table and checked
against OpenSpiel's exploitability of the original object. The file fixes two subsets:

  heldout    the 184 strategies of Table 15: CFR and CFR+ at 1, 2, 4, ..., 2048 iterations, MCCFR seeds 1-3
             on 9 checkpoints, XFP at 1, 2, ..., 512, and the best responses, without exact duplicates
  folds      for every held-out family F of Table 16, the strategies its expanded population adds: every
             family except F and br-pool, minus strategies identical to a held-out one, minus duplicates

    python experiments/leduc/solver_strategies.py --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import os

import numpy as np
import torch

from playread.data.leduc import build_split
from playread.games.leduc import LeducTree, SequenceFormBR, exploitabilities
from playread.strategies.leduc import (
    drop_duplicates,
    nearest_maxabs,
    nearest_tv,
    run_solvers,
    solver_additions,
    solver_key,
)
from playread.utils import setup

HELDOUT_FAMILIES = ("cfr", "cfr+", "es-mccfr", "os-mccfr", "xfp")
CFR_GRID = sorted({int(round(x)) for x in 2 ** np.linspace(0, 12, 49)})
XFP_GRID = sorted({int(round(x)) for x in 2 ** np.linspace(0, 10, 41)})
ES_GRID = sorted({int(round(x)) for x in 10 ** np.linspace(1, 5, 17)})
OS_GRID = sorted({int(round(x)) for x in 10 ** np.linspace(2, 6, 17)})
HELDOUT_GRID = {
    "cfr": [2**i for i in range(12)],
    "cfr+": [2**i for i in range(12)],
    "xfp": [2**i for i in range(10)],
    "es-mccfr": [10, 32, 100, 316, 1000, 3162, 10000, 31623, 100000],
    "os-mccfr": [100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000],
}
HELDOUT_SEEDS = {"es-mccfr": (1, 2, 3), "os-mccfr": (1, 2, 3)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population seed (pool opponents)")
    p.add_argument("--mccfr_seeds", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--n_br_targets", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default="results/leduc/solver_strategies.pt")
    return p.parse_args()


def best_response_targets(split, n: int) -> list[int]:
    """Pool opponents without a smoothed best response in the population, evenly spaced."""
    targets = {p[1] for p in split.prov if p[0] == "br"}
    cand = [j for j, row in enumerate(split.pool_rows) if row not in targets]
    return cand[:: max(1, len(cand) // n)][:n]


def in_heldout(key: tuple) -> bool:
    family, seed, it, _ = key
    if family == "br-pool":
        return True
    return family in HELDOUT_GRID and it in HELDOUT_GRID[family] and seed in HELDOUT_SEEDS.get(family, (0,))


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads).info
    tree = LeducTree()
    split = build_split(tree, seed=a.seed, log=log)
    pool = split.pool
    seeds = [int(s) for s in a.mccfr_seeds.split(",")]
    br_targets = best_response_targets(split, a.n_br_targets)
    jobs = ([(f, 0, CFR_GRID) for f in ("cfr", "cfr+", "dcfr", "lcfr")] + [("xfp", 0, XFP_GRID)]
            + [("os-mccfr", s, OS_GRID) for s in seeds] + [("es-mccfr", s, ES_GRID) for s in seeds]
            + [("br-pool", 0, br_targets, pool)])  # fmt: skip
    log(f"{len(jobs)} solver runs; best responses to pool opponents {br_targets}")
    recs = run_solvers(jobs, a.workers, log)
    tables = np.stack([r["tab"] for r in recs])
    meta = [{k: v for k, v in r.items() if k != "tab"} for r in recs]
    expl_orig = np.array([m["expl_orig"] for m in meta])

    # the converted tables reproduce the algorithms' own exploitability, exactly and through the sequence form
    expl_conv = exploitabilities(tables, a.workers)
    expl_fast = SequenceFormBR(tree).exploitability(tables)
    direct = max(m["direct_diff"] for m in meta if "direct_diff" in m)
    err_conv, err_fast = np.abs(expl_conv - expl_orig).max(), np.abs(expl_fast - expl_orig).max()
    log(f"exploitability of the converted tables vs the policy objects: OpenSpiel {err_conv:.1e}, sequence form "
        f"{err_fast:.1e}; tables vs the solvers' own arrays {direct:.1e}")  # fmt: skip
    assert err_conv < 1e-6 and err_fast < 1e-6
    assert direct < 1e-12 and max(m["illegal"] for m in meta) == 0.0 and all(m["finite"] for m in meta)

    candidates = [i for i, m in enumerate(meta) if in_heldout(solver_key(m))]
    keep, dropped = drop_duplicates(tables[candidates])
    for i, j in dropped:
        log(f"  dropped {solver_key(meta[candidates[i]])}: identical to {solver_key(meta[candidates[j]])}")
    heldout = [candidates[i] for i in keep]
    log(f"held-out set: {len(heldout)} strategies, " + ", ".join(
        f"{f} {sum(meta[i]['family'] == f for i in heldout)}" for f in (*HELDOUT_FAMILIES, "br-pool")))  # fmt: skip
    nn_held, _ = nearest_maxabs(split.tables, tables[heldout])
    log(f"  median max-abs distance to the nearest training strategy {np.median(nn_held):.3f}")

    folds = {}
    for family in HELDOUT_FAMILIES:
        add = solver_additions(tables, meta, heldout, [family])
        test = [i for i in heldout if meta[i]["family"] == family]
        tv_added = nearest_tv(tables[add], tables[test])
        tv_orig = nearest_tv(split.tables, tables[test])
        counts = {f: sum(meta[i]["family"] == f for i in add) for f in sorted({meta[i]["family"] for i in add})}
        folds[family] = dict(add=add, hash=hashlib.md5(tables[add].tobytes()).hexdigest()[:12], tv_added=tv_added,
                             tv_orig=tv_orig)  # fmt: skip
        log(f"  fold {family}: {len(test)} held out, {len(add)} added {counts}; median nearest mean TV: added "
            f"{np.median(tv_added):.3f}, population {np.median(tv_orig):.3f}")  # fmt: skip

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    grids = dict(cfr=CFR_GRID, xfp=XFP_GRID, es=ES_GRID, os=OS_GRID, mccfr_seeds=seeds)
    torch.save(dict(tabs=tables, meta=meta, heldout=heldout, folds=folds, br_targets=br_targets, grids=grids), a.out)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
