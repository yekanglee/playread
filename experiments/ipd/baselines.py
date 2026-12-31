"""The ANP reader, the embedding with a pairwise readout and a no-read prior in the prisoner's dilemma.

Folds, records, opponents and truth are those of train_reader.py: five folds over the 221 library
strategies, a strategy read from its six probe matches and ranked against the three-seed truth over the
215 non-probe library strategies, and the language models read by every fold's model.

    anp     the attentive neural process, trained on the same population and folds with the schedule and
            time budget of the PlayRead reader; its inferred policy plays the real library strategies.
    embed   a contrastive encoder over the six probe matches and an MLP on the pair of embeddings, fitted
            on the scores of the training population (the round robin among training folds, and every
            synthetic strategy's matches against training-fold library strategies). It never plays.
    prior   no reading: each opponent is predicted by the training population's mean score against it.

Each fold writes <out>/baselines_<tag>_f<f>.json and, for the ANP reader, <checkpoints>/anp_<tag>_f<f>.pt.

    python experiments/ipd/baselines.py --tag main_ts0 --train_seed 0 --run_folds 0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from playread.baselines.ipd import IPDANPPlayer, fit_score_readout, train_anp, train_record_encoder
from playread.data.ipd import (
    LANGUAGE_MODELS,
    IPDData,
    heldout_opponents,
    library_eval_set,
    library_folds,
    load_library,
    model_eval_set,
    synthetic_dataset,
)
from playread.evaluation.ipd import clone_scores, spearman
from playread.games.ipd import mean_scores
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main_ts0", help="names the outputs; main_ts<s> for training seed s")
    p.add_argument("--methods", default="anp,embed,prior")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--run_folds", default="all")
    p.add_argument("--n_syn", type=int, default=24000)
    p.add_argument("--n_tgt_syn", type=int, default=8)
    p.add_argument("--n_tgt_lib", type=int, default=3)
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--train_seed", type=int, default=0, help="fold f trains with seed f + 100 * train_seed")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--time_limit", type=float, default=300.0)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--n_tgt", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lib_frac", type=float, default=0.25)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--cap", type=int, default=1024, help="context points per strategy")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--enc_steps", type=int, default=4000)
    p.add_argument("--ro_steps", type=int, default=6000)
    p.add_argument("--enc_batch", type=int, default=64)
    p.add_argument("--ro_batch", type=int, default=16384)
    p.add_argument("--limit_test", type=int, default=0)
    p.add_argument("--tags", default=",".join(LANGUAGE_MODELS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--library", default="results/axelrod_sequences.npz")
    p.add_argument("--truth", default="results/axelrod_perop.npz")
    p.add_argument("--models", default="results/llm_ipd")
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--checkpoints", default="checkpoints/ipd")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.smoke:
        a.n_syn, a.n_tgt_syn, a.n_tgt_lib = 300, 2, 1
        a.steps, a.time_limit, a.batch, a.d, a.layers, a.heads = 30, None, 8, 32, 1, 4
        a.enc_steps, a.ro_steps, a.samples, a.limit_test, a.cap = 30, 200, 1, 3, 128
        a.run_folds, a.tags, a.tag = "0", "qwen3-8b", "smoke"
    return a


def anp_player(net, es, n_opp: int, cap: int, device):
    def make(rows, greedy, seed):
        gm = torch.Generator(device=device).manual_seed(seed)
        ctx = net.memory(
            es.me[rows].to(device).float(),
            es.op[rows].to(device).float(),
            es.mask[rows].to(device),
            cap=cap,
            generator=gm,
        )
        return IPDANPPlayer(net, ctx, n_opp, greedy)

    return make


def embed_fit(a, log, lib, syn, truth, train, seed):
    """Encoder on the population's records, readout on the population's scores."""
    dev = a.device
    n_lib = len(lib.names)
    probe_idx = lib.probe_idx
    pi = torch.tensor(probe_idx)
    lib_cm, lib_co = lib.A[:, pi].to(dev), lib.B[:, pi].to(dev)
    lib_mask = torch.ones(n_lib, 6, dtype=torch.bool)
    for k, p in enumerate(probe_idx):
        lib_mask[p, k] = False
    lib_mask = lib_mask.to(dev)
    syn_cm, syn_co = syn["ctx_me"].to(dev), syn["ctx_op"].to(dev)
    syn_mask = torch.ones(syn_cm.shape[0], 6, dtype=torch.bool, device=dev)
    cm = torch.cat([lib_cm.float(), syn_cm.float()])
    co = torch.cat([lib_co.float(), syn_co.float()])
    mask = torch.cat([lib_mask, syn_mask])
    rows = list(train) + list(range(n_lib, n_lib + syn_cm.shape[0]))  # held-out strategies are not in training
    enc = train_record_encoder(
        cm, co, mask, rows, steps=a.enc_steps, batch_size=a.enc_batch, seed=seed, device=dev, log=log.info
    )

    @torch.no_grad()
    def encode(x, y, m, chunk=256):
        return torch.cat(
            [enc.record(x[c : c + chunk], y[c : c + chunk], m[c : c + chunk]) for c in range(0, x.shape[0], chunk)]
        )

    E_lib = encode(lib_cm.float(), lib_co.float(), lib_mask)
    E_syn = encode(syn_cm.float(), syn_co.float(), syn_mask)
    # labels: the round robin among training folds (probes excluded as opponents), and every synthetic
    # strategy's matches against training-fold library strategies, the reader's target matches
    tr = torch.tensor(sorted(train), dtype=torch.long)
    is_tr = torch.zeros(n_lib, dtype=torch.bool)
    is_tr[tr] = True
    ii, jj, yy = [], [], []
    for i in tr.tolist():
        js = [j for j in tr.tolist() if j != i and j not in probe_idx]
        ii += [i] * len(js)
        jj += js
        yy += [float(truth[i, j]) for j in js]
    Ei = E_lib[torch.tensor(ii, device=dev)]
    Ej = E_lib[torch.tensor(jj, device=dev)]
    Y = torch.tensor(yy, device=dev, dtype=torch.float32)
    tl = syn["tgt_lib"]
    ok = (tl >= 0) & is_tr[tl.clamp(min=0)]
    r, c = ok.nonzero(as_tuple=True)
    sc = mean_scores(syn["tgt_me"][r, c], syn["tgt_op"][r, c])[0].to(dev)
    Ei = torch.cat([Ei, E_syn[r.to(dev)]])
    Ej = torch.cat([Ej, E_lib[tl[r, c].to(dev)]])
    Y = torch.cat([Y, sc])
    log.info("  readout labels: %d pairs (%d library x library, %d synthetic x library)", len(Y), len(yy), len(sc))
    ro = fit_score_readout(Ei, Ej, Y, steps=a.ro_steps, batch_size=a.ro_batch, seed=seed, device=dev, log=log.info)
    return enc, ro, E_lib


@torch.no_grad()
def embed_predict(enc, ro, E_lib, es, device) -> np.ndarray:
    E = enc.record(es.me.to(device).float(), es.op.to(device).float(), es.mask.to(device))
    opp = es.opponents
    return (
        torch.stack([ro(E[i][None].expand(opp.shape[1], -1), E_lib[opp[i].to(device)]) for i in range(len(E))])
        .cpu()
        .numpy()
    )


def prior_predict(truth, train, opponents) -> np.ndarray:
    return np.stack(
        [[float(np.nanmean([truth[t, j] for t in train if t != j])) for j in row.tolist()] for row in opponents]
    )


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    dev = a.device
    log.info("args %s", vars(a))
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.checkpoints, exist_ok=True)
    lib = load_library(a.library)
    n_lib = len(lib.names)
    probe_idx = lib.probe_idx
    truth = np.load(a.truth, allow_pickle=True)["P"]
    methods = a.methods.split(",")
    syn = synthetic_dataset(a.out, a.n_syn, a.n_tgt_syn, a.n_tgt_lib, a.data_seed, device=dev)
    folds = library_folds(n_lib, a.folds)
    run_folds = list(range(a.folds)) if a.run_folds == "all" else [int(x) for x in a.run_folds.split(",")]

    def lib_rho(pred, test, es):
        return [
            spearman(pred[i][: es.n_valid[i]], truth[k][heldout_opponents(k, probe_idx, n_lib)])
            for i, k in enumerate(test)
        ]

    res = {m: {"lib": np.full(n_lib, np.nan), "llm": {}} for m in methods}
    les, lreal, used = model_eval_set(lib, a.models, a.tags.split(","))
    log.info("language models: %s", used)
    for f in run_folds:
        test = folds[f][: a.limit_test] if a.limit_test else folds[f]
        train = [i for i in range(n_lib) if i not in folds[f]]
        fs = f + 100 * a.train_seed
        log.info(
            "fold %d: %d library + %d synthetic training strategies, %d held out", f, len(train), a.n_syn, len(test)
        )
        es = library_eval_set(lib, test)
        if "prior" in methods:
            res["prior"]["lib"][test] = lib_rho(prior_predict(truth, train, es.opponents), test, es)
            pl = prior_predict(truth, train, les.opponents)
            res["prior"]["llm"][f] = {t: float(spearman(pl[i], lreal[i])) for i, t in enumerate(used)}
            log.info(
                "   prior: held-out library %+.3f | %s",
                np.nanmean(res["prior"]["lib"][test]),
                " ".join(f"{t} {v:.3f}" for t, v in res["prior"]["llm"][f].items()),
            )
        if "anp" in methods:
            t0 = time.time()
            data = IPDData(syn, lib, train, device=dev, library_fraction=a.lib_frac)
            net = train_anp(
                data,
                d=a.d,
                layers=a.layers,
                heads=a.heads,
                steps=a.steps,
                time_limit=a.time_limit,
                batch_size=a.batch,
                n_targets=a.n_tgt,
                lr=a.lr,
                cap=a.cap,
                seed=fs,
                device=dev,
                log=log.info,
            )
            log.info(
                "   anp trained: %.2fM parameters (%.0fs)",
                sum(p.numel() for p in net.parameters()) / 1e6,
                time.time() - t0,
            )
            t0 = time.time()
            with torch.no_grad():
                sc, _ = clone_scores(
                    anp_player(net, es, es.opponents.shape[1], a.cap, dev),
                    es.opponents,
                    samples=a.samples,
                    greedy=False,
                    seed=fs,
                    chunk=a.chunk,
                    device=dev,
                )
                sl, _ = clone_scores(
                    anp_player(net, les, les.opponents.shape[1], a.cap, dev),
                    les.opponents,
                    samples=a.samples,
                    greedy=False,
                    seed=fs,
                    chunk=a.chunk,
                    device=dev,
                )
            res["anp"]["lib"][test] = lib_rho(sc, test, es)
            res["anp"]["llm"][f] = {t: float(spearman(sl[i], lreal[i])) for i, t in enumerate(used)}
            np.save(os.path.join(a.out, f"baselines_{a.tag}_anp_llmpred_f{f}.npy"), sl)
            torch.save(net.state_dict(), os.path.join(a.checkpoints, f"anp_{a.tag}_f{f}.pt"))
            log.info(
                "   anp: held-out library %+.3f | %s (%.0fs)",
                np.nanmean(res["anp"]["lib"][test]),
                " ".join(f"{t} {v:.3f}" for t, v in res["anp"]["llm"][f].items()),
                time.time() - t0,
            )
        if "embed" in methods:
            t0 = time.time()
            enc, ro, E_lib = embed_fit(a, log, lib, syn, truth, train, fs)
            res["embed"]["lib"][test] = lib_rho(embed_predict(enc, ro, E_lib, es, dev), test, es)
            pl = embed_predict(enc, ro, E_lib, les, dev)
            res["embed"]["llm"][f] = {t: float(spearman(pl[i], lreal[i])) for i, t in enumerate(used)}
            np.save(os.path.join(a.out, f"baselines_{a.tag}_embed_llmpred_f{f}.npy"), pl)
            log.info(
                "   embed: held-out library %+.3f | %s (%.0fs)",
                np.nanmean(res["embed"]["lib"][test]),
                " ".join(f"{t} {v:.3f}" for t, v in res["embed"]["llm"][f].items()),
                time.time() - t0,
            )
        out = {}
        for m in methods:
            per = np.full(n_lib, np.nan)
            per[test] = res[m]["lib"][test]
            llm = {str(f): res[m]["llm"][f]} if f in res[m]["llm"] else {}
            out[m] = dict(
                lib_mean=float(np.nanmean(per)),
                lib_per=[None if np.isnan(x) else float(x) for x in per],
                llm=llm,
                llm_mean=dict(llm.get(str(f), {})),
            )
        Path(os.path.join(a.out, f"baselines_{a.tag}_f{f}.json")).write_text(
            json.dumps(dict(args=vars(a), fold=f, used=used, **out), indent=1)
        )
    for m in methods:
        done = ~np.isnan(res[m]["lib"])
        log.info(
            "  %-6s held-out library (%d): %+.3f | %s",
            m,
            int(done.sum()),
            np.nanmean(res[m]["lib"]),
            " ".join(f"{t} {np.mean([v[t] for v in res[m]['llm'].values()]):.3f}" for t in used),
        )


if __name__ == "__main__":
    main()
