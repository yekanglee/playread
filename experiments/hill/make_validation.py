"""Validation strategies for choosing between configurations without touching the test strategies.

201 strategies from an independent draw (the families in the proportions of the extra training
strategies), recorded as the training records, with 32-start ground truth against the evaluation pool.

    python experiments/hill/make_validation.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from playread.data.hill import extra_population, matchups, population, record_probes_cross
from playread.evaluation.metrics import spearman
from playread.utils import setup

VALIDATION_SEED_OFFSET = 104729


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--n", type=int, default=200, help="strategies before rounding per family")
    p.add_argument("--n_pool", type=int, default=100)
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--out", default="results/hill/validation.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    log = setup()
    seed = a.seed + VALIDATION_SEED_OFFSET
    torch.manual_seed(seed)
    pop, train, _ = population(seed=a.seed)
    pool = train[: a.n_pool]
    validation = extra_population(a.n, seed)
    ids = list(range(len(pop), len(pop) + len(validation)))
    pop = pop + validation
    rec = record_probes_cross(pop, ids, 3, seed=seed, device=a.device, chunk=2048)
    families = [v["family"] for v in validation]
    out = dict(records={k: rec[k].cpu() for k in ("state", "action", "opp_action")}, families=families, truth={},
               M=32, seed=seed)  # fmt: skip
    for c in map(int, a.conditions.split(",")):
        first = matchups(pop, ids, pool, c, 16, seed=8001 + c, device=a.device, chunk=2048)
        second = matchups(pop, ids, pool, c, 16, seed=8101 + c, device=a.device, chunk=2048)
        out["truth"][c] = (first + second) / 2
        rho = float(np.nanmean(spearman(first.numpy(), second.numpy())))
        log.info("condition %d: split halves agree at %.3f, reliability of the mean %.3f", c, rho, 2 * rho / (1 + rho))
    log.info("%d strategies, families %s", len(ids), dict(zip(*np.unique(families, return_counts=True))))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(out, a.out)
    log.info("saved %s", a.out)


if __name__ == "__main__":
    main()
