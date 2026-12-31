"""Zero-shot reads of Leduc strategies produced by learning algorithms (Table 15).

The 184 held-out strategies of experiments/leduc/solver_strategies.py lie outside the generators of the
population. Nothing is retrained: the readers of experiments/leduc/train_reader.py are loaded, and the
population basis is refit on the CPU with the population seed, as are lam and alpha.

    python experiments/leduc/read_solver_strategies.py --readers main,main2
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from scipy.stats import rankdata

from playread.baselines.leduc import PopulationBaselines, fit_basis
from playread.data.leduc import (
    BUDGETS,
    N_PROBE_TOKEN,
    REGIMES,
    build_split,
    heldout_sets,
    rank_correlation,
    reach_weights,
    record_signature,
    score_tables,
    table_distances,
)
from playread.games.leduc import LeducTree, check_valid, exploitabilities, normalise
from playread.models.leduc import LeducPlayRead
from playread.strategies.leduc import nearest_maxabs, solver_key
from playread.utils import setup

FAMILIES = ("cfr", "cfr+", "es-mccfr", "os-mccfr", "xfp", "br-pool")
ALGORITHM_SET = 2  # record seed index after the mlp and mixed sets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategies", default="results/leduc/solver_strategies.pt")
    p.add_argument("--readers", default="main,main2", help="run tags of experiments/leduc/train_reader.py")
    p.add_argument("--checkpoint_pattern", default="checkpoints/leduc/reader_{}.pt")
    p.add_argument("--seed", type=int, default=0, help="population seed")
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--basis_epochs", type=int, default=3000)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/leduc/solver_reads.pt")
    return p.parse_args()


def boot_ci(v: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    idx = rng.integers(0, len(v), (n, len(v)))
    return np.percentile(np.nanmean(v[idx], 1), [2.5, 97.5])


def spearman_ties(x, y) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def boot_rank_difference(ea, eb, truth, rng: np.random.Generator, n: int) -> np.ndarray:
    """Interval of the difference of two exploitability Spearman correlations, resampling strategies."""
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(truth), len(truth))
        vals.append(spearman_ties(ea[i], truth[i]) - spearman_ties(eb[i], truth[i]))
    return np.percentile(vals, [2.5, 97.5])


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads).info
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    tree = LeducTree()
    split = build_split(tree, seed=a.seed, log=log)
    pool, kmax = split.pool, max(BUDGETS)
    tests = heldout_sets(tree, a.n_test, seed=a.seed, log=log)

    S = torch.load(a.strategies, map_location="cpu", weights_only=False)
    tables = S["tabs"][S["heldout"]]
    keys = [solver_key(S["meta"][i]) for i in S["heldout"]]
    n = len(tables)
    groups = [("all", np.arange(n))] + [(f, np.array([i for i, x in enumerate(keys) if x[0] == f])) for f in FAMILIES]
    groups.append(("all but br-pool", np.array([i for i, x in enumerate(keys) if x[0] != "br-pool"])))
    nn_alg, _ = nearest_maxabs(split.tables, tables)
    nn_mlp, _ = nearest_maxabs(split.tables, tests["mlp"][0])
    log(f"{n} held-out strategies; median max-abs distance to the nearest training strategy {np.median(nn_alg):.3f} "
        f"(mlp set {np.median(nn_mlp):.3f})")  # fmt: skip

    truth = tree.margins(tables, pool)
    expl = exploitabilities(tables, a.workers)
    log(f"truth: payoff spread {truth.std():.3f}, mean exploitability {expl.mean():.3f}")
    records = split.test_records(tables, kmax, ALGORITHM_SET)

    basis, mu, prec = fit_basis(tree, split.tables, split.fit_rows, K=a.K, epochs=a.basis_epochs, seed=a.seed, log=log)
    baselines = PopulationBaselines(tree, basis, mu, prec, split.popmean)
    baselines.tune(split.train_records(split.tables, kmax), split.val_rows, kmax)
    log(f"lam {baselines.lam}, alpha {baselines.alpha}")

    readers = {}
    for tag in a.readers.split(","):
        model = LeducPlayRead(tree, d=a.d, heads=a.heads, enc_layers=a.enc_layers, dec_layers=a.dec_layers,
                              n_probe=N_PROBE_TOKEN)  # fmt: skip
        model.load_state_dict(torch.load(a.checkpoint_pattern.format(tag), map_location="cpu"))
        readers["ours" if not readers else f"ours_{tag}"] = model.eval().requires_grad_(False)
    methods = ["tabular", "shrinkage", "basis", *readers]

    rows = list(range(n))
    reach = reach_weights(tree, tables, normalise(split.popmean, tree.mask))
    scores = {}
    for m in REGIMES:
        reads = {}
        for k in BUDGETS:
            for method in methods:
                if method in readers:
                    reads[(m, k, method)] = readers[method].infer_tables(records[m], rows, k, chunk=8)
                else:
                    reads[(m, k, method)] = baselines.read(method, records[m], rows, k, m)
        assert all(check_valid(tree, r)["ok"] for r in reads.values())
        expl_reads = exploitabilities(np.concatenate(list(reads.values())), a.workers).reshape(len(reads), n)
        for key, er in zip(reads, expl_reads):
            scores[key] = score_tables(tree, reads[key], truth, pool, er) | table_distances(tree, reads[key], tables,
                                                                                           reach)  # fmt: skip
        log(f"  scored {m}")

    def gmean(field, key, ix):
        return float(np.nanmean(scores[key][field][ix]))

    def expl_rank(key, ix):
        return rank_correlation(scores[key]["expl_read"][ix], expl[ix])

    for title, fn in (
        ("payoff Spearman", lambda key, ix: gmean("spearman", key, ix)),
        ("exploitability Spearman", expl_rank),
        ("payoff MAE", lambda key, ix: gmean("mae", key, ix)),
        ("mean exploitability of the read (truth in the last column)", lambda key, ix: gmean("expl_read", key, ix)),
    ):  # fmt: skip
        log(f"\n  {title}\n{'group':>16} {'regime':>6} {'k':>3} | " + " ".join(f"{x:>10}" for x in methods))
        for m in REGIMES:
            for g, ix in groups:
                for k in BUDGETS:
                    vals = " ".join(f"{fn((m, k, x), ix):>10.3f}" for x in methods)
                    tail = f" {expl[ix].mean():>9.3f}" if title.startswith("mean expl") else ""
                    log(f"{g:>16} {m:>6} {k:>3} | {vals}{tail}")

    qs = np.quantile(expl, [1 / 3, 2 / 3])
    terciles = [("low", expl <= qs[0]), ("mid", (expl > qs[0]) & (expl <= qs[1])), ("high", expl > qs[1])]
    log(f"\n  by tercile of true exploitability (edges {qs[0]:.3f}, {qs[1]:.3f}), probe records")
    for name, sel in terciles:
        ix = np.nonzero(sel)[0]
        log(f"  {name}: median sd of the true payoffs over the pool {np.median(truth[ix].std(1)):.3f}")
        for k in BUDGETS:
            log(f"{name:>16} {k:>3} | " + " ".join(f"{gmean('spearman', ('probe', k, x), ix):>10.3f}" for x in methods))

    log(f"\n  reader minus basis, paired over strategies (95% bootstrap interval, {a.n_boot} resamples)")
    rng = np.random.default_rng(0)
    paired = {}
    for reader in readers:
        for m in REGIMES:
            for g, ix in groups:
                for k in BUDGETS:
                    sa, sb = scores[(m, k, reader)], scores[(m, k, "basis")]
                    d = sa["spearman"][ix] - sb["spearman"][ix]
                    ci = boot_ci(d, rng, a.n_boot)
                    dm = sa["mae"][ix] - sb["mae"][ix]
                    cim = boot_ci(dm, rng, a.n_boot)
                    de = expl_rank((m, k, reader), ix) - expl_rank((m, k, "basis"), ix)
                    cie = boot_rank_difference(sa["expl_read"][ix], sb["expl_read"][ix], expl[ix], rng, a.n_boot)
                    paired[(reader, m, g, k)] = dict(sp=float(np.nanmean(d)), sp_ci=ci, mae=float(dm.mean()),
                                                     mae_ci=cim, ex=float(de), ex_ci=cie)  # fmt: skip
                    log(f"  {reader:>10} {g:>16} {m:>6} {k:>3} | payoff Spearman {np.nanmean(d):+.3f} "
                        f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | MAE {dm.mean():+.3f} | exploitability Spearman {de:+.3f} "
                        f"[{cie[0]:+.3f}, {cie[1]:+.3f}]")  # fmt: skip

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    signatures = {(m, k): record_signature(records[m], k) for m in REGIMES for k in BUDGETS}
    torch.save(dict(args=vars(a), keys=keys, truth=truth, expl_true=expl, scores=scores, paired=paired,
                    groups=dict(groups), lam=baselines.lam, alpha=baselines.alpha, basis=baselines.state_dict(),
                    record_signature=signatures, methods=methods), a.out)  # fmt: skip
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
