"""Train the prisoner's dilemma reader and score it on held-out library strategies and language models.

The population is 24000 synthetic strategies with six probe matches and eleven target matches each, plus
the library strategies of the training folds. Five folds over the 221 library strategies: a held-out
strategy never enters training as a record, a target or the opponent of a target match.

Each held-out library strategy is read from its six probe matches (a probe from the other five), its
inferred policy plays the other non-probe library strategies, and the per-opponent scores are ranked
against the three-seed truth. Each language model is read by every fold's reader and ranked against its
real scores. The count table and the seed ceiling are scored on the same strategies.

The paper's readers (Table 17, Figure 5c) are the defaults with --train_seed 0, 1, 2; --interactive
--no_library_oracle gives the interactive-imitation readers trained without library oracles.

    python experiments/ipd/train_reader.py --train_seed 0                                   # -> steps8k_ts0
    python experiments/ipd/train_reader.py --train_seed 0 --interactive --no_library_oracle  # -> interactive_ts0
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from playread.baselines.ipd import cell_counts, count_table
from playread.data.ipd import (
    LANGUAGE_MODELS,
    IPDData,
    Library,
    heldout_opponents,
    library_eval_set,
    library_folds,
    load_library,
    model_eval_set,
    synthetic_dataset,
)
from playread.evaluation.ipd import clone_scores, spearman
from playread.games.ipd import mean_scores, play_tables
from playread.models.ipd import IPDReader, IPDReaderPlayer
from playread.strategies.ipd import sample_population
from playread.training.ipd import IPDInteractive, train_reader
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default=None, help="run name; default steps<thousands>k_ts<seed>, or interactive_ts<seed>")
    p.add_argument("--smoke", action="store_true", help="tiny run of every stage")
    data = p.add_argument_group("data")
    data.add_argument("--library", default="results/axelrod_sequences.npz")
    data.add_argument("--truth", default="results/axelrod_perop.npz")
    data.add_argument("--models", default="results/llm_ipd", help="recorded language-model matches")
    data.add_argument("--n_syn", type=int, default=24000)
    data.add_argument("--n_tgt_syn", type=int, default=8)
    data.add_argument("--n_tgt_lib", type=int, default=3)
    data.add_argument("--data_seed", type=int, default=0)
    model = p.add_argument_group("model")
    model.add_argument("--d", type=int, default=128)
    model.add_argument("--enc_layers", type=int, default=2)
    model.add_argument("--dec_layers", type=int, default=3)
    train = p.add_argument_group("training")
    train.add_argument("--train_seed", type=int, default=0, help="fold f trains with seed f + 100 * train_seed")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--run_folds", default="all")
    train.add_argument("--steps", type=int, default=8000)
    train.add_argument("--time_limit", type=float, default=None, help="seconds per fold")
    train.add_argument("--batch", type=int, default=48)
    train.add_argument("--n_tgt", type=int, default=4)
    train.add_argument("--lr", type=float, default=6e-4)
    train.add_argument("--lib_frac", type=float, default=0.25)
    train.add_argument("--no_autocast", action="store_true", help="train in fp32 on CUDA")
    train.add_argument("--interactive", action="store_true", help="interactive imitation")
    train.add_argument("--copies", type=int, default=2, help="interactive matches per strategy and batch")
    train.add_argument("--beta_fraction", type=float, default=0.5)
    train.add_argument("--no_library_oracle", action="store_true", help="only synthetic strategies as oracles")
    ev = p.add_argument_group("evaluation")
    ev.add_argument("--samples", type=int, default=3)
    ev.add_argument("--chunk", type=int, default=10)
    ev.add_argument("--limit_test", type=int, default=0)
    ev.add_argument("--tags", default=",".join(LANGUAGE_MODELS))
    io = p.add_argument_group("io")
    io.add_argument("--out", default="results/ipd")
    io.add_argument("--checkpoints", default="checkpoints/ipd", help="reader_<tag>_fold<f>.pt, loaded when present")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.tag is None:
        a.tag = ("interactive" if a.interactive else f"steps{a.steps // 1000}k") + f"_ts{a.train_seed}"
    if a.smoke:
        a.n_syn, a.n_tgt_syn, a.n_tgt_lib, a.steps, a.batch = 300, 2, 1, 20, 8
        a.d, a.enc_layers, a.dec_layers, a.samples, a.limit_test = 32, 1, 1, 1, 3
        a.run_folds, a.tags, a.tag = "0", "qwen3-8b,glm4-9b", "smoke"
    return a


def count_table_scores(lib: Library, truth: np.ndarray) -> np.ndarray:
    """Spearman of the count table read from each strategy's probe matches, played exactly against the
    full-record table of every opponent."""
    n = len(lib.names)
    coop, visits, opened = cell_counts(lib.A.numpy(), lib.B.numpy())
    probe_idx = lib.probe_idx

    def table(i, opps):
        return count_table(coop[i, opps].sum(0), visits[i, opps].sum(0)), opened[i, opps].mean()

    full = [table(k, [j for j in range(n) if j != k]) for k in range(n)]
    rho = np.full(n, np.nan)
    for k in range(n):
        oth = heldout_opponents(k, probe_idx, n)
        tk, ok = table(k, [p for p in probe_idx if p != k])
        mine, _ = play_tables(tk, ok, [full[e][0] for e in oth], [full[e][1] for e in oth])
        rho[k] = spearman(mine, truth[k, oth])
    return rho


def reader_player(net: IPDReader, es, n_opp: int, device):
    def make(rows, greedy, seed):
        memory = net.memory(es.me[rows].to(device), es.op[rows].to(device), es.mask[rows].to(device))
        return IPDReaderPlayer(net, memory, n_opp, greedy)

    return make


@torch.no_grad()
def teacher_forced(net: IPDReader, lib: Library, ks, device, n_opp: int = 16, seed: int = 0) -> np.ndarray:
    """Cross-entropy and accuracy of the next move in 16 of each held-out strategy's other matches."""
    rng = np.random.default_rng(seed)
    es = library_eval_set(lib, ks)
    probe_idx = lib.probe_idx
    out = []
    for i, k in enumerate(ks):
        js = rng.choice([j for j in range(len(lib.names)) if j != k and j not in probe_idx], n_opp, replace=False)
        memory = net.memory(es.me[i : i + 1].to(device), es.op[i : i + 1].to(device), es.mask[i : i + 1].to(device))
        tm, to = lib.A[k, js][None].to(device), lib.B[k, js][None].to(device)
        lg = net(memory, tm, to)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, tm.float())
        out.append((float(bce), float(((lg > 0).float() == tm.float()).float().mean())))
    return np.array(out)


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    dev = a.device
    log.info("args %s", vars(a))
    lib = load_library(a.library)
    n_lib = len(lib.names)
    truth = np.load(a.truth, allow_pickle=True)["P"]
    probe_idx = lib.probe_idx
    syn = synthetic_dataset(a.out, a.n_syn, a.n_tgt_syn, a.n_tgt_lib, a.data_seed, device=dev)
    fam = np.bincount(syn["params"]["family"].numpy(), minlength=7)
    log.info(
        "synthetic population %d: families MEM/FSM/RATE/GRUDGE/CYCLE/TIME/PROBER = %s, deterministic %.2f, "
        "defect rate in targets %.3f",
        a.n_syn,
        fam.tolist(),
        (syn["params"]["eps"] == 0).float().mean(),
        syn["tgt_me"].float().mean(),
    )
    folds = library_folds(n_lib, a.folds)
    run_folds = list(range(a.folds)) if a.run_folds == "all" else [int(x) for x in a.run_folds.split(",")]

    t = time.time()
    rho_count = count_table_scores(lib, truth)
    log.info("count table: %+.3f (%.0fs)", np.nanmean(rho_count), time.time() - t)
    seed0 = mean_scores(lib.A, lib.B)[0].numpy()
    ceil = np.array(
        [
            spearman(seed0[k, oth], truth[k, oth])
            for k, oth in ((k, heldout_opponents(k, probe_idx, n_lib)) for k in range(n_lib))
        ]
    )
    log.info("seed ceiling (seed-0 scores against the three-seed truth): %+.3f", np.nanmean(ceil))

    res_path = os.path.join(a.out, f"scores_{a.tag}.npz")
    rho_lib = {"sampled": np.full(n_lib, np.nan), "greedy": np.full(n_lib, np.nan)}
    tf_lib = np.full((n_lib, 2), np.nan)
    fold_of = np.full(n_lib, -1)
    llm_pred, llm_rho, train_info = {}, {}, {}
    os.makedirs(a.checkpoints, exist_ok=True)
    for f in run_folds:
        test = folds[f][: a.limit_test] if a.limit_test else folds[f]
        train = [i for i in range(n_lib) if i not in folds[f]]
        fs = f + 100 * a.train_seed
        torch.manual_seed(fs)
        net = IPDReader(d=a.d, enc_layers=a.enc_layers, dec_layers=a.dec_layers).to(dev)
        ck = os.path.join(a.checkpoints, f"reader_{a.tag}_fold{f}.pt")
        if os.path.exists(ck):
            net.load_state_dict(torch.load(ck, map_location=dev))
            log.info("fold %d: loaded %s", f, ck)
        else:
            data = IPDData(syn, lib, train, device=dev, library_fraction=a.lib_frac)
            n_par = sum(p.numel() for p in net.parameters())
            log.info(
                "fold %d: %d library + %d synthetic training strategies, %d held out; %.2fM parameters",
                f,
                len(train),
                a.n_syn,
                len(folds[f]),
                n_par / 1e6,
            )
            interactive = None
            if a.interactive:
                interactive = IPDInteractive(
                    syn["params"],
                    sample_population(a.n_syn, syn["seed"] + 7919),
                    copies=a.copies,
                    beta_fraction=a.beta_fraction,
                    library_oracle=not a.no_library_oracle,
                )
            t = time.time()
            hist = train_reader(
                net,
                data,
                steps=a.steps,
                batch_size=a.batch,
                n_targets=a.n_tgt,
                lr=a.lr,
                seed=fs,
                time_limit=a.time_limit,
                interactive=interactive,
                autocast=not a.no_autocast,
                device=dev,
                log=log.info,
                log_every=max(1, a.steps // 10),
            )
            train_info[f] = dict(seconds=time.time() - t, final=hist[-1] if hist else None)
            torch.save(net.state_dict(), ck)
            log.info("  trained in %.0fs", time.time() - t)
            del data
        net.eval()

        t = time.time()
        tf = teacher_forced(net, lib, test, dev, seed=fs)
        tf_lib[test] = tf
        fold_of[test] = f
        es = library_eval_set(lib, test)
        for mode in ("sampled", "greedy"):
            with torch.no_grad():
                sc, _ = clone_scores(
                    reader_player(net, es, es.opponents.shape[1], dev),
                    es.opponents,
                    samples=a.samples,
                    greedy=mode == "greedy",
                    seed=10 + f,
                    chunk=a.chunk,
                    device=dev,
                )
            for i, k in enumerate(test):
                v = es.n_valid[i]
                rho_lib[mode][k] = spearman(sc[i, :v], truth[k, es.opponents[i, :v].numpy()])
        log.info(
            "  held-out library (%d): sampled %+.3f  greedy %+.3f | count table %+.3f | teacher-forced accuracy "
            "%.3f (%.0fs)",
            len(test),
            np.nanmean(rho_lib["sampled"][test]),
            np.nanmean(rho_lib["greedy"][test]),
            np.nanmean(rho_count[test]),
            tf[:, 1].mean(),
            time.time() - t,
        )

        t = time.time()
        les, lreal, used = model_eval_set(lib, a.models, a.tags.split(","))
        for mode in ("sampled", "greedy"):
            with torch.no_grad():
                sc, _ = clone_scores(
                    reader_player(net, les, les.opponents.shape[1], dev),
                    les.opponents,
                    samples=a.samples,
                    greedy=mode == "greedy",
                    seed=20 + f,
                    chunk=a.chunk,
                    device=dev,
                )
            for i, tag in enumerate(used):
                llm_pred.setdefault((tag, mode), []).append(sc[i])
                llm_rho.setdefault((tag, mode), []).append(spearman(sc[i], lreal[i]))
        log.info(
            "  language models (sampled / greedy): %s (%.0fs)",
            "  ".join(
                f"{tag} {llm_rho[(tag, 'sampled')][-1]:+.3f}/{llm_rho[(tag, 'greedy')][-1]:+.3f}" for tag in used
            ),
            time.time() - t,
        )
        np.savez(
            res_path,
            rho_sampled=rho_lib["sampled"],
            rho_greedy=rho_lib["greedy"],
            rho_count=rho_count,
            ceiling=ceil,
            tf=tf_lib,
            fold_of=fold_of,
            names=np.array(lib.names),
            llm_tags=np.array(used),
            llm_real=np.array(lreal, dtype=object),
            **{f"llm_pred_{tag}_{mode}": np.array(v) for (tag, mode), v in llm_pred.items()},
            **{f"llm_rho_{tag}_{mode}": np.array(v) for (tag, mode), v in llm_rho.items()},
            args=json.dumps(vars(a)),
            train_info=json.dumps(train_info),
        )

    done = fold_of >= 0
    for mode in ("sampled", "greedy"):
        r = rho_lib[mode][done]
        d = r - rho_count[done]
        bs = np.random.default_rng(0)
        ci = np.percentile([np.nanmean(d[bs.integers(0, len(d), len(d))]) for _ in range(2000)], [2.5, 97.5])
        log.info(
            "reader, %-7s: mean %+.3f  median %+.3f  minus count table %+.3f [95%% CI %+.3f, %+.3f]",
            mode,
            np.nanmean(r),
            np.nanmedian(r),
            np.nanmean(d),
            ci[0],
            ci[1],
        )
    log.info(
        "count table %+.3f   seed ceiling %+.3f   teacher-forced accuracy %.3f",
        np.nanmean(rho_count[done]),
        np.nanmean(ceil[done]),
        np.nanmean(tf_lib[done, 1]),
    )
    for tag in dict.fromkeys(t for t, _ in llm_rho):
        log.info(
            "  %-14s sampled %+.3f +- %.3f   greedy %+.3f +- %.3f",
            tag,
            np.mean(llm_rho[(tag, "sampled")]),
            np.std(llm_rho[(tag, "sampled")]),
            np.mean(llm_rho[(tag, "greedy")]),
            np.std(llm_rho[(tag, "greedy")]),
        )
    log.info("saved %s", res_path)


if __name__ == "__main__":
    main()
