"""Train PlayRead on the Leduc population and score it against the three table reads (Tables 3 and 14).

Every method reads the same nested records of the mlp and mixed held-out sets, against the probe panel
and against pool opponents, and every read becomes a table that is scored exactly: Spearman and MAE of
the margins over the 100 pool opponents, and Spearman of the exploitability across the held-out set.
The three runs of the paper are --tag main, --tag main2 (same seed) and --tag main3 --reader_seed 1;
memory tuning on top of them is experiments/leduc/tune_memory.py.

    python experiments/leduc/train_reader.py --tag main
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from playread.baselines.leduc import PopulationBaselines, fit_basis
from playread.data.leduc import (
    HELDOUT_SETS,
    N_PROBE_TOKEN,
    REGIMES,
    build_split,
    exact_truth,
    heldout_sets,
    rank_correlation,
    record_signature,
    record_stats,
    score_tables,
)
from playread.games.leduc import LeducTree, check_valid, exploitabilities
from playread.models.leduc import LeducPlayRead
from playread.training.leduc import train_reader
from playread.utils import setup

METHODS = ("tabular", "shrinkage", "basis", "ours")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group("data")
    data.add_argument("--seed", type=int, default=0, help="population, records and targets")
    data.add_argument("--n_base", type=int, default=2400)
    data.add_argument("--n_temp", type=int, default=600)
    data.add_argument("--n_mix", type=int, default=600)
    data.add_argument("--n_br", type=int, default=200)
    data.add_argument("--n_val", type=int, default=100)
    data.add_argument("--n_test", type=int, default=200)
    data.add_argument("--n_opp", type=int, default=100, help="opponent pool size")
    data.add_argument("--budgets", default="1,4,16,64")
    data.add_argument("--n_tgt_hands", type=int, default=16, help="hands per strategy for on-policy targets")
    model = p.add_argument_group("model")
    model.add_argument("--d", type=int, default=128)
    model.add_argument("--heads", type=int, default=4)
    model.add_argument("--enc_layers", type=int, default=2)
    model.add_argument("--dec_layers", type=int, default=3)
    train = p.add_argument_group("training")
    train.add_argument("--reader_seed", type=int, default=None, help="initialisation and training (default --seed)")
    train.add_argument("--steps", type=int, default=30000)
    train.add_argument("--batch", type=int, default=32)
    train.add_argument("--n_query", type=int, default=96)
    train.add_argument("--lr", type=float, default=6e-4)
    train.add_argument("--dagger_from", type=float, default=0.6)
    train.add_argument("--dagger_every", type=int, default=2)
    train.add_argument("--time_limit", type=float, default=None, help="seconds; the schedule follows the clock")
    base = p.add_argument_group("baselines")
    base.add_argument("--K", type=int, default=16)
    base.add_argument("--basis_epochs", type=int, default=3000)
    io = p.add_argument_group("io")
    io.add_argument("--tag", default="main")
    io.add_argument("--checkpoint", default="", help="load instead of training when the file exists")
    io.add_argument("--out", default="")
    io.add_argument("--workers", type=int, default=8, help="processes for OpenSpiel exploitability")
    io.add_argument("--threads", type=int, default=4)
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def paired_bootstrap(d: np.ndarray, rng: np.random.Generator, n: int = 2000) -> np.ndarray:
    return np.percentile([np.nanmean(d[rng.integers(0, len(d), len(d))]) for _ in range(n)], [2.5, 97.5])


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads).info
    dev = a.device
    budgets = [int(x) for x in a.budgets.split(",")]
    kmax = max(budgets)
    reader_seed = a.seed if a.reader_seed is None else a.reader_seed
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    tree = LeducTree()
    split = build_split(tree, a.n_base, a.n_temp, a.n_mix, a.n_br, a.n_val, a.n_opp, seed=a.seed, log=log)
    tests = heldout_sets(tree, a.n_test, seed=a.seed, log=log)
    train_seeds = {x for p in split.prov for x in p[1:] if isinstance(x, int)}
    for name, (_, prov) in tests.items():
        assert not train_seeds & {x for p in prov for x in p[1:] if isinstance(x, int)}, f"{name} shares seeds"
    pool = split.pool
    log(
        f"population {len(split.tables)} ({len(split.fit_rows)} fit + {len(split.val_rows)} validation), "
        f"pool {len(pool)}, held-out " + ", ".join(f"{k} {len(v[0])}" for k, v in tests.items())
    )

    truth, expl = {}, {}
    for name, (tables, _) in tests.items():
        truth[name], expl[name] = exact_truth(tree, tables, pool, a.workers, device=dev)
        log(f"  {name}: payoff spread {truth[name].std():.3f}, mean exploitability {expl[name].mean():.3f}")
    err = tree.verify_sequence_form(np.concatenate([tests["mlp"][0][:4], pool[:4]]), n_pairs=12, seed=1)
    log(f"sequence form vs OpenSpiel expected_game_score, 12 ordered pairs: max |difference| {err:.1e}")

    rec_train = split.train_records(split.tables, kmax)
    rec_test = {name: split.test_records(tests[name][0], kmax, i) for i, name in enumerate(HELDOUT_SETS)}
    for k in budgets:
        decisions, states = record_stats(tree, rec_test["mlp"]["probe"], k)
        log(f"  mlp probe records at k={k}: {decisions:.1f} decisions, {states:.1f} distinct information states")
    targets = split.targets(split.tables, a.n_tgt_hands)

    basis, mu, prec = fit_basis(tree, split.tables, split.fit_rows, K=a.K, epochs=a.basis_epochs, device=dev,
                                seed=a.seed, log=log)  # fmt: skip
    baselines = PopulationBaselines(tree, basis, mu, prec, split.popmean, device=dev)
    for m, (ls, als) in baselines.tune({m: rec_train[m] for m in REGIMES}, split.val_rows, kmax).items():
        log(f"  {m}: basis lam {baselines.lam[m]} ({ls}), shrinkage alpha {baselines.alpha[m]} ({als})")

    torch.manual_seed(reader_seed)
    model = LeducPlayRead(tree, d=a.d, heads=a.heads, enc_layers=a.enc_layers, dec_layers=a.dec_layers,
                          n_probe=N_PROBE_TOKEN).to(dev)  # fmt: skip
    log(f"reader: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    checkpoint = a.checkpoint or f"checkpoints/leduc/reader_{a.tag}.pt"
    hist = []
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=dev))
        log(f"loaded {checkpoint}")
    else:
        hist = train_reader(
            model, tree, [rec_train[m] for m in REGIMES], split.fit_rows, targets, split.tables, budgets,
            steps=a.steps, batch=a.batch, n_query=a.n_query, lr=a.lr, dagger_from=a.dagger_from,
            dagger_every=a.dagger_every, pool=pool, seed=reader_seed, time_limit=a.time_limit, device=dev,
            log=log, log_every=max(1, a.steps // 15),
        )  # fmt: skip
        os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    model.eval()

    scores, signatures = {}, {}
    for name, (tables, _) in tests.items():
        rows = list(range(len(tables)))
        for m in REGIMES:
            rec = rec_test[name][m]
            reads = {}
            for k in budgets:
                signatures[(name, m, k)] = record_signature(rec, k)
                for method in METHODS[:3]:
                    reads[(k, method)] = baselines.read(method, rec, rows, k, m)
                reads[(k, "ours")] = model.infer_tables(rec, rows, k, chunk=8)
            assert all(check_valid(tree, r)["ok"] for r in reads.values())
            flat = np.concatenate(list(reads.values()))
            expl_reads = exploitabilities(flat, a.workers).reshape(len(reads), len(rows))
            for (k, method), er in zip(reads, expl_reads):
                s = score_tables(tree, reads[(k, method)], truth[name], pool, er, device=dev)
                s["expl_spearman"] = rank_correlation(er, expl[name])
                scores.setdefault((name, m, k), {})[method] = s
            log(f"  scored {name}/{m}")

    for title, field, fn in (
        ("payoff Spearman (mean over strategies)", "spearman", np.nanmean),
        ("exploitability Spearman (across strategies)", "expl_spearman", float),
        ("payoff MAE", "mae", np.mean),
    ):  # fmt: skip
        log(f"\n  {title}\n{'set':>6} {'regime':>7} {'k':>4} | " + " ".join(f"{x:>10}" for x in METHODS))
        for name in tests:
            for m in REGIMES:
                for k in budgets:
                    vals = " ".join(f"{fn(scores[(name, m, k)][x][field]):>10.3f}" for x in METHODS)
                    log(f"{name:>6} {m:>7} {k:>4} | {vals}")

    log("\n  ours minus the best baseline in payoff Spearman, paired over strategies (95% bootstrap interval)")
    rng = np.random.default_rng(0)
    for name in tests:
        for m in REGIMES:
            for k in budgets:
                s = scores[(name, m, k)]
                best = max(METHODS[:3], key=lambda x, s=s: np.nanmean(s[x]["spearman"]))
                d = s["ours"]["spearman"] - s[best]["spearman"]
                lo, hi = paired_bootstrap(d, rng)
                log(f"  {name:>6} {m:>7} k={k:>3} vs {best:<9} {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}], "
                    f"better on {(d > 0).mean():.0%}")  # fmt: skip

    log("\n  payoff Spearman on the mixed set by family")
    prov = tests["mixed"][1]
    for m in REGIMES:
        for k in budgets:
            for family in sorted({p[0] for p in prov}):
                idx = [i for i, p in enumerate(prov) if p[0] == family]
                vals = " ".join(f"{np.nanmean(scores[('mixed', m, k)][x]['spearman'][idx]):>10.3f}" for x in METHODS)
                log(f"{m:>7} {k:>4} {family:>7} | {vals}")

    out = a.out or f"results/leduc/reader_{a.tag}.pt"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    result = dict(args=vars(a), scores=scores, truth=truth, expl_true=expl, lam=baselines.lam, alpha=baselines.alpha,
                  record_signature=signatures, hist=hist, checkpoint=checkpoint)  # fmt: skip
    torch.save(result, out)
    log(f"saved {out}")


if __name__ == "__main__":
    main()
