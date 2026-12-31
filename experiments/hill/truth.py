"""Ground-truth payoffs of the test strategies against the evaluation pool.

Each margin is the mean over 32 random starts, played as two independent halves of 16; the agreement
of the halves gives the reliability of the full mean (Spearman-Brown).

    python experiments/hill/truth.py --conditions 0,1,2,3,4,5,6,7,8
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from playread.data.hill import matchups, population
from playread.evaluation.metrics import spearman
from playread.utils import setup


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--n_train", type=int, default=500)
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--n_pool", type=int, default=100)
    p.add_argument("--conditions", default="4,7,8")
    p.add_argument("--n_starts", type=int, default=32)
    p.add_argument("--out", default="results/hill/truth32.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    log = setup()
    pop, train, test = population(seed=a.seed)
    test, pool = test[: a.n_test], train[: a.n_train][: a.n_pool]
    out = dict(truth={}, test=test, pool=pool, M=a.n_starts)
    half = a.n_starts // 2
    for c in map(int, a.conditions.split(",")):
        first = matchups(pop, test, pool, c, half, seed=7001 + c, device=a.device, chunk=2048)
        second = matchups(pop, test, pool, c, half, seed=7101 + c, device=a.device, chunk=2048)
        out["truth"][c] = (first + second) / 2
        rho = float(np.nanmean(spearman(first.numpy(), second.numpy())))
        log.info("condition %d: split halves agree at %.3f, reliability of the mean %.3f", c, rho, 2 * rho / (1 + rho))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(out, a.out)
    log.info("saved %s", a.out)


if __name__ == "__main__":
    main()
