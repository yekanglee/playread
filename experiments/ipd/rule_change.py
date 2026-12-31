"""Changed rules of the prisoner's dilemma (Table 19).

A library strategy is read from its six probe matches of the published game and its inferred policy then
plays the real library strategies under a changed rule; the truth is replayed under the same rule. No
reader is retrained and no label from the changed rule reaches any reader. The rules are arguments of
axelrod.Match (published: turns=200, prob_end=None, game=(3, 0, 5, 1), noise=0):

    noise05    each chosen move is flipped with probability 0.05 and both sides see the flipped move
    turns100   100 turns
    turns50    50 turns
    probend    every turn ends the match with probability 1/200; the strategies are told the length is
               unknown
    game43     temptation payoff 4 instead of 5

Longer matches are left out because both PlayRead and the ANP reader have 200 learned positions.

Methods, all reading the same six probe matches:

    ours     the PlayRead reader, five folds x training seeds, memory tuned on the record (100 steps,
             learning rate 0.01, the setting chosen by memory_tuning.py)
    count    the count table, played through the simulator so that the rule reaches it
    anp      the ANP reader of baselines.py
    prior    the mean score of the training folds against each opponent in the published game; it never
             plays, so what it loses measures how much the rule reorders the truth

    python experiments/ipd/rule_change.py --stage truth --rule noise05
    python experiments/ipd/rule_change.py --stage read --rule noise05
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from playread.baselines.ipd import IPDANP, CountTablePlayer, IPDANPPlayer, cell_counts, count_table
from playread.data.ipd import heldout_opponents, library_eval_set, library_folds, load_library
from playread.evaluation.ipd import clone_scores, spearman
from playread.games.ipd import LibraryPlayer, Rule, play
from playread.models.ipd import IPDReader, IPDReaderPlayer
from playread.training.ipd import tune_memory
from playread.utils import setup

RULES = {
    "standard": Rule(),
    "noise05": Rule(noise=0.05),
    "turns100": Rule(turns=100),
    "turns50": Rule(turns=50),
    "probend": Rule(prob_end=1.0 / 200),
    "game43": Rule(game=(3.0, 0.0, 4.0, 1.0)),
}


def rule_args(rule: Rule) -> dict:
    """The arguments that differ from the published game."""
    default = asdict(Rule())
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(rule).items() if v != default[k]}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="read", choices=["truth", "read"])
    p.add_argument("--rule", default="standard", choices=list(RULES))
    p.add_argument("--methods", default="ours,count,anp,prior")
    p.add_argument("--seeds", default="0,1,2", help="training seeds of ours")
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--reader", default="checkpoints/ipd/reader_steps8k_ts{seed}_fold{fold}.pt")
    p.add_argument("--mt_steps", type=int, default=100, help="memory-tuning steps of ours; 0 is the plain read")
    p.add_argument("--mt_lr", type=float, default=0.01)
    p.add_argument("--anp", default="checkpoints/ipd/anp_main_ts{seed}_f{fold}.pt")
    p.add_argument("--anp_seeds", default="0")
    p.add_argument("--reps", type=int, default=4, help="plays per pair in the truth; even, for split halves")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--modes", default="sampled,greedy")
    p.add_argument("--chunk", type=int, default=8, help="read strategies per batch")
    p.add_argument("--pair_chunk", type=int, default=2048, help="pairs per batch in the truth")
    p.add_argument("--cap", type=int, default=1024)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--anp_d", type=int, default=256)
    p.add_argument("--anp_layers", type=int, default=2)
    p.add_argument("--anp_heads", type=int, default=8)
    p.add_argument("--library", default="results/axelrod_sequences.npz")
    p.add_argument("--published_truth", default="results/axelrod_perop.npz")
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--device", default="cpu", help="the cost is the library strategies' Python, not the net")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit_pairs", type=int, default=0, help="stop the truth after this many pairs")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.reps, a.limit_pairs, a.folds, a.samples, a.chunk, a.pair_chunk = 2, 300, "0", 1, 2, 300
    if a.reps % 2:
        p.error("--reps must be even")
    return a


def truth_stage(a, log, lib, rule: Rule, path: str) -> None:
    n_lib = len(lib.names)
    pairs = np.array([(i, j) for i in range(n_lib) for j in range(i + 1, n_lib)])
    if a.limit_pairs:
        pairs = pairs[: a.limit_pairs]
    log.info("%d unordered pairs x %d plays", len(pairs), a.reps)
    P = np.full((a.reps, n_lib, n_lib), np.nan)
    for r in range(a.reps):
        t1 = time.time()
        for s in range(0, len(pairs), a.pair_chunk):
            blk = pairs[s : s + a.pair_chunk]
            n = len(blk)
            sd = (np.arange(n) * 7919 + r * 104729 + s * 15485863) % (2**31 - 1)
            kw = rule.library_kwargs()
            A, B = play(
                LibraryPlayer(blk[:, 0], sd, **kw),
                LibraryPlayer(blk[:, 1], sd + 13, **kw),
                n,
                turns=rule.turns,
                device="cpu",
                generator=torch.Generator().manual_seed(1000 * r + s),
                noise=rule.noise,
            )
            x, y = rule.scores(A, B, seed=7 + 1000 * r + s)
            P[r, blk[:, 0], blk[:, 1]] = x.numpy()
            P[r, blk[:, 1], blk[:, 0]] = y.numpy()
            if s % (20 * a.pair_chunk) == 0:
                log.info("  rep %d: %d/%d pairs (%.0fs)", r, s + n, len(pairs), time.time() - t1)
    # split-half reliability per strategy over its own opponents, Spearman-Brown corrected
    h1, h2 = np.nanmean(P[0::2], 0), np.nanmean(P[1::2], 0)
    probe_idx = lib.probe_idx
    rel = np.array(
        [
            spearman(h1[k, oth], h2[k, oth])
            for k, oth in ((k, heldout_opponents(k, probe_idx, n_lib)) for k in range(n_lib))
        ],
        float,
    )
    rh = np.nanmean(rel)
    np.savez(
        path,
        P=np.nanmean(P, 0),
        P_reps=P,
        rel=rel,
        names=np.array(lib.names),
        rule=a.rule,
        kw=json.dumps(rule_args(rule)),
    )
    log.info(
        "saved %s; mean score %.3f, truth reliability %.3f (half against half %.3f)",
        path,
        np.nanmean(P),
        2 * rh / (1 + rh),
        rh,
    )


def count_tables(lib, ks) -> tuple[np.ndarray, np.ndarray]:
    """Each strategy's count table from its probe records."""
    coop, visits, opened = cell_counts(lib.A.numpy(), lib.B.numpy())
    tables, opens = [], []
    for k in ks:
        sel = [p for p in lib.probe_idx if p != k]
        tables.append(count_table(coop[k, sel].sum(0), visits[k, sel].sum(0)))
        opens.append(opened[k, sel].mean())
    return np.stack(tables), np.array(opens)


def count_scores(lib, es, ks, fold: int, greedy: bool, rule: Rule, samples: int, chunk: int, device) -> np.ndarray:
    """Count tables of strategies ks played through the simulator under the rule -> scores [len(ks), m]."""
    tab, opens = count_tables(lib, ks)
    if greedy:  # the likelier move, as the other readers' greedy play
        tab, opens = (tab > 0.5).astype(float), (opens > 0.5).astype(float)
    m = es.opponents.shape[1]
    sc = np.zeros((len(ks), m))
    reps = 1 if greedy else samples
    for rp in range(reps):
        g = torch.Generator(device=device).manual_seed(100 + fold + 1000 * rp)
        for s in range(0, len(ks), chunk):
            b = min(len(ks), s + chunk) - s
            pl = CountTablePlayer(tab[s : s + b], opens[s : s + b], m)
            sd = (torch.arange(b * m) * 7919 + fold * 104729 + rp * 15485863 + s) % (2**31 - 1)
            library = LibraryPlayer(es.opponents[s : s + b].reshape(-1), sd, **rule.library_kwargs())
            A, B = play(pl, library, b * m, turns=rule.turns, device=device, generator=g, noise=rule.noise)
            x = rule.scores(A.cpu(), B.cpu(), seed=13 + fold + 1000 * rp + s)[0]
            sc[s : s + b] += x.view(b, m).numpy() / reps
    return sc


def load_reader(a, ck: str) -> IPDReader:
    net = IPDReader(d=a.d, enc_layers=a.enc_layers, dec_layers=a.dec_layers).to(a.device)
    net.load_state_dict(torch.load(ck, map_location=a.device))
    return net.eval()


def load_anp(a, ck: str) -> IPDANP:
    net = IPDANP(a.anp_d, a.anp_layers, a.anp_heads).to(a.device)
    net.load_state_dict(torch.load(ck, map_location=a.device))
    return net.eval()


def reader_maker(net: IPDReader, es, mt_steps: int, mt_lr: float, device):
    """PlayRead's inferred policies for clone_scores, the memory tuned on the record for mt_steps steps."""

    def make(rows, greedy, seed):
        memory = tune_memory(net, es.me[rows], es.op[rows], es.mask[rows], mt_steps, mt_lr, seed, device)
        return IPDReaderPlayer(net, memory, es.opponents.shape[1], greedy)

    return make


def anp_maker(net: IPDANP, es, cap: int, device):
    """The ANP reader's inferred policies for clone_scores."""

    def make(rows, greedy, seed):
        with torch.no_grad():
            ctx = net.memory(
                es.me[rows].to(device).float(),
                es.op[rows].to(device).float(),
                es.mask[rows].to(device),
                cap=cap,
                generator=torch.Generator(device=device).manual_seed(seed),
            )
        return IPDANPPlayer(net, ctx, es.opponents.shape[1], greedy)

    return make


def read_stage(a, log, lib, rule: Rule, truth_path: str) -> None:
    dev = a.device
    n_lib = len(lib.names)
    tr = np.load(truth_path, allow_pickle=True)
    P_rule, rel = tr["P"], tr["rel"]
    P_pub = np.load(a.published_truth, allow_pickle=True)["P"]
    rh = np.nanmean(rel)
    log.info("truth under %s: mean score %.3f, reliability %.3f", a.rule, np.nanmean(P_rule), 2 * rh / (1 + rh))
    folds = library_folds(n_lib, 5)
    path = os.path.join(a.out, f"rule_{a.rule}.json")
    out = {
        "rule": a.rule,
        "kw": rule_args(rule),
        "mean_score": float(np.nanmean(P_rule)),
        "reliability": float(2 * rh / (1 + rh)),
        "cells": json.loads(Path(path).read_text()).get("cells", {}) if os.path.exists(path) else {},
    }
    fold_list = [int(f) for f in a.folds.split(",")]

    def record(key, rho):
        r = np.array(rho, float)
        out["cells"][key] = dict(
            mean=float(np.nanmean(r)),
            median=float(np.nanmedian(r)),
            n=int(np.isfinite(r).sum()),
            per=[None if not np.isfinite(x) else float(x) for x in r],
        )
        log.info("  %s: Spearman %+.4f over %d strategies", key, np.nanmean(r), np.isfinite(r).sum())
        Path(path).write_text(json.dumps(out, indent=1))

    for meth in a.methods.split(","):
        seeds = {"ours": a.seeds, "anp": a.anp_seeds}.get(meth, "0")
        for s in map(int, seeds.split(",")):
            for mode in ["point"] if meth == "prior" else a.modes.split(","):
                key = f"{meth}_s{s}_{mode}" + ("" if len(fold_list) == 5 else f"_f{''.join(map(str, fold_list))}")
                if meth == "ours":
                    key += f"_mt{a.mt_steps}" if a.mt_steps else ""
                if key in out["cells"]:
                    log.info("  %s already measured", key)
                    continue
                rho = np.full(n_lib, np.nan)
                t1 = time.time()
                complete = True
                for f in fold_list:
                    ks = folds[f]
                    es = library_eval_set(lib, ks)
                    if meth == "prior":
                        train = [i for i in range(n_lib) if i not in ks]
                        for i, k in enumerate(ks):
                            o = es.opponents[i, : es.n_valid[i]].numpy()
                            rho[k] = spearman(
                                np.nanmean(P_pub[np.ix_([x for x in train if x != k], o)], 0), P_rule[k, o]
                            )
                        continue
                    if meth == "count":
                        sc = count_scores(lib, es, ks, f, mode == "greedy", rule, a.samples, a.chunk, dev)
                    else:
                        ck = (a.reader if meth == "ours" else a.anp).format(seed=s, fold=f)
                        if not os.path.exists(ck):
                            log.info("  missing %s", ck)
                            complete = False
                            break
                        if meth == "ours":
                            make = reader_maker(load_reader(a, ck), es, a.mt_steps, a.mt_lr, dev)
                        else:
                            make = anp_maker(load_anp(a, ck), es, a.cap, dev)
                        sc, _ = clone_scores(
                            make,
                            es.opponents,
                            samples=a.samples,
                            greedy=mode == "greedy",
                            seed=10 + f + 100 * s,
                            chunk=a.chunk,
                            device=dev,
                            rule=rule,
                        )
                    for i, k in enumerate(ks):
                        o = es.opponents[i, : es.n_valid[i]].numpy()
                        rho[k] = spearman(sc[i, : es.n_valid[i]], P_rule[k, o])
                if complete:
                    record(key, rho)
                    log.info("    (%.0fs)", time.time() - t1)
    log.info("saved %s", path)


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    os.makedirs(a.out, exist_ok=True)
    rule = RULES[a.rule]
    log.info("rule %s: %s", a.rule, rule)
    lib = load_library(a.library)
    truth_path = os.path.join(a.out, f"rule_truth_{a.rule}_r{a.reps}{'_smoke' if a.limit_pairs else ''}.npz")
    if a.stage == "truth":
        if os.path.exists(truth_path):
            log.info("%s exists", truth_path)
            return
        truth_stage(a, log, lib, rule, truth_path)
    else:
        if not os.path.exists(truth_path):
            raise SystemExit(f"missing {truth_path}: run --stage truth --rule {a.rule} first")
        read_stage(a, log, lib, rule, truth_path)


if __name__ == "__main__":
    main()
