"""How differently the 221 library strategies act (behavioral diversity appendix).

Every strategy faces the same 40 fixed sequences of 200 opponent moves (an axelrod MockPlayer replays a
predetermined list), from mostly defecting to mostly cooperating, and we record its probability of
cooperating in every round. Two strategies are compared by the mean absolute difference of these
probabilities: 0 for identical behaviour, 1 for always opposite moves. Stochastic strategies are averaged
over 8 seeds; the two halves of the seeds give the same strategy's noise floor.

    python experiments/ipd/behaviour_diversity.py
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from playread.games.ipd import library_names, library_pool

N_SEQ, T, R = 40, 200, 8


def sequences() -> list:
    import axelrod as axl

    rng = np.random.default_rng(71)
    out = []
    for k in range(N_SEQ):
        p = 0.1 + 0.8 * k / (N_SEQ - 1)
        out.append([axl.Action.C if rng.random() < p else axl.Action.D for _ in range(T)])
    return out


def fingerprint(i: int) -> tuple[int, bool, np.ndarray]:
    import axelrod as axl

    warnings.filterwarnings("ignore")
    S = library_pool()[i]
    seqs = sequences()
    stochastic = axl.Classifiers["stochastic"](S())
    reps = R if stochastic else 1
    F = np.zeros((reps, N_SEQ, T))
    for r in range(reps):
        for k, seq in enumerate(seqs):
            match = axl.Match((S(), axl.MockPlayer(actions=seq)), turns=T, seed=1000 * r + k)
            F[r, k] = [1.0 if a == axl.Action.C else 0.0 for a, _ in match.play()]
    return i, stochastic, F


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    a = p.parse_args()
    n = len(library_names())
    with Pool(a.workers) as pool:
        res = sorted(pool.map(fingerprint, range(n), chunksize=1))
    P = np.stack([F.mean(0) for _, _, F in res]).reshape(n, -1)  # cooperation probability per cell
    stochastic = np.array([s for _, s, _ in res])
    D = np.abs(P[:, None, :] - P[None, :, :]).mean(-1)
    pairs = D[np.triu_indices(n, 1)]
    nearest = np.where(np.eye(n, dtype=bool), np.inf, D).min(1)
    floor = [float(np.abs(F[: R // 2].mean(0) - F[R // 2 :].mean(0)).mean()) for _, s, F in res if s]
    out = dict(
        n=n,
        n_stochastic=int(stochastic.sum()),
        cells=int(P.shape[1]),
        pair_p05=float(np.percentile(pairs, 5)),
        pair_median=float(np.median(pairs)),
        pair_p95=float(np.percentile(pairs, 95)),
        nn_median=float(np.median(nearest)),
        n_identical_pairs=int((pairs < 1e-9).sum()),
        n_pairs=int(len(pairs)),
        stochastic_self_floor_median=float(np.median(floor)) if floor else None,
        mean_coop=float(P.mean()),
    )
    os.makedirs(a.out, exist_ok=True)
    Path(os.path.join(a.out, "behaviour_diversity.json")).write_text(json.dumps(out, indent=1))
    np.save(os.path.join(a.out, "behaviour_fingerprints.npy"), P.astype(np.float32))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
