"""Memory tuning in the prisoner's dilemma: the reader's memory entries are fitted on the record itself.

With one probe match hidden from the memory, the reader predicts the strategy's moves in it (binary
cross-entropy); the weights stay fixed and no score is used.

    --stage select   fresh synthetic strategies (a population seed never used in training), read from
                     their six probe matches and scored against the 215 non-probe library strategies.
                     A setting is adopted only if its mean Spearman beats no tuning by more than 0.002.
                     No held-out library strategy and no language model is touched.
    --stage test     the chosen setting and the plain read, with the same seeds, for the six language
                     models and for the held-out library strategies of every fold, over all readers.

The test stage gives the PlayRead and untuned columns of Table 17 and the PlayRead bar of Figure 5c.

    python experiments/ipd/memory_tuning.py --stage select
    python experiments/ipd/memory_tuning.py --stage test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from playread.data.ipd import LANGUAGE_MODELS, library_eval_set, library_folds, load_library, model_eval_set
from playread.evaluation.ipd import clone_scores, spearman
from playread.games.ipd import TURNS, LibraryPlayer, mean_scores, play
from playread.models.ipd import IPDReader, IPDReaderPlayer, Memory
from playread.strategies.ipd import PROBES, SyntheticPlayer, probe_population, sample_population
from playread.training.ipd import tune_memory
from playread.utils import setup

UNTUNED = "0:0.0"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["select", "test"])
    p.add_argument("--n_val", type=int, default=120)
    p.add_argument("--val_seed", type=int, default=424242)
    p.add_argument("--grid", default="0:0,30:0.01,100:0.01,300:0.01,100:0.03", help="steps:lr settings")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument(
        "--readers",
        default="steps8k_ts0:0,steps8k_ts1:0,steps8k_ts2:0",
        help="select: tag:fold readers the criterion averages over",
    )
    p.add_argument("--train_tags", default="steps8k_ts0,steps8k_ts1,steps8k_ts2", help="test: reader tags")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--skip_library", action="store_true", help="test: language models only")
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--library", default="results/axelrod_sequences.npz")
    p.add_argument("--truth", default="results/axelrod_perop.npz")
    p.add_argument("--models", default="results/llm_ipd")
    p.add_argument("--checkpoints", default="checkpoints/ipd", help="reader_<tag>_fold<f>.pt")
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--choice", default="", help="default <out>/memory_tuning_choice.json")
    p.add_argument("--result", default="", help="default <out>/memory_tuning_<stage>.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.choice = a.choice or os.path.join(a.out, "memory_tuning_choice.json")
    a.result = a.result or os.path.join(a.out, f"memory_tuning_{a.stage}.json")
    return a


def load_reader(a, tag: str, fold: int) -> IPDReader:
    net = IPDReader(d=128, enc_layers=2, dec_layers=3).to(a.device)
    net.load_state_dict(torch.load(os.path.join(a.checkpoints, f"reader_{tag}_fold{fold}.pt"), map_location=a.device))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def scores(a, net: IPDReader, memory: Memory, opponents: torch.Tensor, seed: int) -> np.ndarray:
    """Sampled play of the inferred policies against library opponents [n, m] -> scores [n, m]."""
    mem, km, c = memory

    def make(rows, greedy, _seed):
        return IPDReaderPlayer(net, (mem[rows], km[rows], c[rows]), opponents.shape[1], greedy)

    mine, _ = clone_scores(make, opponents, samples=a.samples, greedy=False, seed=seed, chunk=a.chunk, device=a.device)
    return mine


def validation_set(a, others: list[int]) -> dict:
    """Fresh synthetic strategies: probe records, and two plays against each non-probe library strategy."""
    path = os.path.join(a.out, f"memory_tuning_val_n{a.n_val}_s{a.val_seed}.pt")
    if os.path.exists(path):
        return torch.load(path)
    n, dev = a.n_val, a.device
    pop, probes = sample_population(n, a.val_seed), probe_population()
    g = torch.Generator(device=dev).manual_seed(a.val_seed)
    me = torch.zeros(n, len(PROBES), TURNS, dtype=torch.int8)
    op = torch.zeros_like(me)
    rows = torch.arange(n)
    for k in range(len(PROBES)):
        A, B = play(
            SyntheticPlayer(pop, rows), SyntheticPlayer(probes, torch.full((n,), k)), n, device=dev, generator=g
        )
        me[:, k], op[:, k] = A.cpu(), B.cpu()
    truth = torch.zeros(n, len(others))
    for rep in range(2):
        r = rows.repeat_interleave(len(others))
        lib = torch.tensor(others).repeat(n)
        sd = (torch.arange(len(r)) * 104729 + 17 + rep * 7) % (2**31 - 1)
        for s in range(0, len(r), 8192):
            sl = slice(s, s + 8192)
            A, B = play(
                SyntheticPlayer(pop, r[sl]), LibraryPlayer(lib[sl], sd[sl]), len(r[sl]), device=dev, generator=g
            )
            truth.view(-1)[sl] += mean_scores(A.cpu(), B.cpu())[0] / 2
    val = dict(cm=me, co=op, truth=truth)
    torch.save(val, path)
    return val


def select(a, log, lib) -> None:
    probe_idx = lib.probe_idx
    others = [e for e in range(len(lib.names)) if e not in probe_idx]
    val = validation_set(a, others)
    n = val["cm"].shape[0]
    mask = torch.ones(n, len(PROBES), dtype=torch.bool)
    opp = torch.tensor(others).repeat(n, 1)
    log.info("%d fresh synthetic strategies (population seed %d), %d library opponents", n, a.val_seed, len(others))
    res = json.loads(Path(a.result).read_text()) if os.path.exists(a.result) else {}
    grid = [(int(s), float(lr)) for s, lr in (x.split(":") for x in a.grid.split(","))]
    for rd in a.readers.split(","):
        tag, fold = rd.split(":")
        net = load_reader(a, tag, int(fold))
        for steps, lr in grid:
            key = f"{rd}_steps{steps}_lr{lr}"
            if key in res:
                continue
            memory = tune_memory(net, val["cm"], val["co"], mask, steps, lr, seed=0, device=a.device)
            sc = scores(a, net, memory, opp, seed=48)
            res[key] = float(np.nanmean([spearman(sc[i], val["truth"][i].numpy()) for i in range(n)]))
            log.info("%s: validation Spearman %.4f", key, res[key])
            Path(a.result).write_text(json.dumps(res, indent=1))
    table = {
        f"{s}:{lr}": float(np.mean([res[f"{rd}_steps{s}_lr{lr}"] for rd in a.readers.split(",")])) for s, lr in grid
    }
    base = table[UNTUNED]
    best = max(table, key=table.get)
    pick = best if table[best] > base + 0.002 else UNTUNED
    choice = dict(
        steps=int(pick.split(":")[0]), lr=float(pick.split(":")[1]), criterion=table[pick], untuned=base, table=table
    )
    Path(a.choice).write_text(json.dumps(choice, indent=1))
    log.info("chosen %s (%.4f against %.4f untuned); saved %s", pick, table[pick], base, a.choice)


def test(a, log, lib) -> None:
    choice = json.loads(Path(a.choice).read_text())
    steps, lr = choice["steps"], choice["lr"]
    log.info("test stage with steps %d lr %g (chosen on fresh synthetic strategies)", steps, lr)
    truth = np.load(a.truth, allow_pickle=True)["P"]
    out = json.loads(Path(a.result).read_text()) if os.path.exists(a.result) else {}
    les, lreal, used = model_eval_set(lib, a.models, LANGUAGE_MODELS)
    folds = library_folds(len(lib.names), a.folds)
    train_tags = a.train_tags.split(",")
    for ttag in train_tags:
        for f in range(a.folds):
            net = load_reader(a, ttag, f)
            for name, st in (("plain", 0), ("tuned", steps)):
                key = f"llm_{ttag}_f{f}_{name}"
                if key not in out:
                    memory = tune_memory(net, les.me, les.op, les.mask, st, lr, f, device=a.device)
                    sc = scores(a, net, memory, les.opponents, seed=20 + f)
                    out[key] = {tag: float(spearman(sc[i], lreal[i])) for i, tag in enumerate(used)}
                    out[key + "_pred"] = {tag: [round(float(x), 4) for x in sc[i]] for i, tag in enumerate(used)}
                    log.info("%s: %s", key, "  ".join(f"{t} {v:+.3f}" for t, v in out[key].items()))
                    Path(a.result).write_text(json.dumps(out, indent=1))
                key = f"lib_{ttag}_f{f}_{name}"
                if a.skip_library or key in out:
                    continue
                es = library_eval_set(lib, folds[f])
                memory = tune_memory(net, es.me, es.op, es.mask, st, lr, f, device=a.device)
                sc = scores(a, net, memory, es.opponents, seed=10 + f)
                out[key] = {
                    str(k): float(spearman(sc[i, : es.n_valid[i]], truth[k, es.opponents[i, : es.n_valid[i]].numpy()]))
                    for i, k in enumerate(folds[f])
                }
                log.info("%s: held-out library (%d) %+.4f", key, len(folds[f]), np.nanmean(list(out[key].values())))
                Path(a.result).write_text(json.dumps(out, indent=1))
    log.info("means over the %d readers", len(train_tags) * a.folds)
    for tag in used:
        vals = {
            nm: [out[f"llm_{t}_f{f}_{nm}"][tag] for t in train_tags for f in range(a.folds)]
            for nm in ("plain", "tuned")
        }
        log.info("  %-14s plain %.3f   tuned %.3f", tag, np.mean(vals["plain"]), np.mean(vals["tuned"]))
    if not a.skip_library:
        for name in ("plain", "tuned"):
            v = [
                np.nanmean([x for f in range(a.folds) for x in out[f"lib_{t}_f{f}_{name}"].values()])
                for t in train_tags
            ]
            log.info(
                "  held-out library, %s: %.4f (per training seed %s)",
                name,
                np.mean(v),
                ", ".join(f"{x:.4f}" for x in v),
            )


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    os.makedirs(a.out, exist_ok=True)
    lib = load_library(a.library)
    (select if a.stage == "select" else test)(a, log, lib)


if __name__ == "__main__":
    main()
