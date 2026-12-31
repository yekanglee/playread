"""Records for the iterated prisoner's dilemma.

A strategy's record is its six matches against the probe panel. The library strategies' records and
targets come from the published round robin (one 200-turn match per ordered pair). Synthetic strategies
get their probe matches and target matches against random synthetic and library strategies here. A
language model's record and truth come from its recorded matches against the library.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from playread.games.ipd import LIBRARY_SIZE, TURNS, LibraryPlayer, play
from playread.strategies.ipd import PROBES, SyntheticPlayer, probe_population, sample_population

logger = logging.getLogger(__name__)

LANGUAGE_MODELS = ("qwen3-8b", "llama3.1-8b", "ministral-8b", "gemma2-9b", "glm4-9b", "qwen3-14b")
N_OPPONENTS = LIBRARY_SIZE - len(PROBES)  # opponents outside a strategy's probe panel


class Library(NamedTuple):
    """The published round robin: names [n] and the moves of row against column, A and B [n, n, T]."""

    names: list[str]
    A: Tensor
    B: Tensor

    @property
    def index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.names)}

    @property
    def probe_idx(self) -> list[int]:
        index = self.index
        return [index[p] for p in PROBES]


def load_library(path: str = "results/axelrod_sequences.npz") -> Library:
    q = np.load(path, allow_pickle=True)
    return Library([str(x) for x in q["names"]], torch.tensor(q["A"]), torch.tensor(q["B"]))


def library_folds(n: int = LIBRARY_SIZE, k: int = 5) -> list[list[int]]:
    """Five random folds over the library strategies; each is held out once."""
    perm = np.random.default_rng(0).permutation(n)
    return [sorted(f.tolist()) for f in np.array_split(perm, k)]


def heldout_opponents(k: int, probe_idx: Sequence[int], n: int = LIBRARY_SIZE) -> list[int]:
    """Opponents of strategy k at evaluation: all but itself and its probes (a probe reads the other five)."""
    sel = [p for p in probe_idx if p != k]
    return [e for e in range(n) if e != k and e not in sel]


class EvalSet(NamedTuple):
    """Records me, op [n, 6, T], valid probe matches [n, 6], opponents [n, 215] padded with the first one."""

    me: Tensor
    op: Tensor
    mask: Tensor
    opponents: Tensor
    n_valid: list[int]


def library_eval_set(lib: Library, ks: Sequence[int]) -> EvalSet:
    probe_idx = lib.probe_idx
    me, op, mask, opp, valid = [], [], [], [], []
    for k in ks:
        oth = heldout_opponents(k, probe_idx, len(lib.names))
        me.append(lib.A[k, probe_idx])
        op.append(lib.B[k, probe_idx])
        mask.append(torch.tensor([p != k for p in probe_idx]))
        valid.append(len(oth))
        opp.append(oth + [oth[0]] * (N_OPPONENTS - len(oth)))
    return EvalSet(torch.stack(me), torch.stack(op), torch.stack(mask), torch.tensor(opp), valid)


def load_matches(root: str, tag: str) -> np.lib.npyio.NpzFile:
    return np.load(os.path.join(root, tag, "matches.npz"), allow_pickle=True)


def model_eval_set(lib: Library, root: str, tags: Sequence[str]) -> tuple[EvalSet, list[np.ndarray], list[str]]:
    """Language models read from their probe matches, with their real scores against the other opponents.

    Returns the set, the real scores per model and the models found under `root`.
    """
    index = lib.index
    me, op, opp, real, used = [], [], [], [], []
    for tag in tags:
        if not os.path.exists(os.path.join(root, tag, "matches.npz")):
            logger.info("missing %s", os.path.join(root, tag, "matches.npz"))
            continue
        m = load_matches(root, tag)
        names = [str(x) for x in m["opp"]]
        a = torch.tensor(m["llm_defect"].astype(np.int8))
        b = torch.tensor(m["opp_defect"].astype(np.int8))
        me.append(torch.stack([a[names.index(p)] for p in PROBES]))
        op.append(torch.stack([b[names.index(p)] for p in PROBES]))
        others = [o for o in names if o in index and o not in PROBES]
        opp.append([index[o] for o in others])
        real.append(np.array([m["llm_score"][names.index(o)] for o in others], float))
        used.append(tag)
    mask = torch.ones(len(used), len(PROBES), dtype=torch.bool)
    return EvalSet(torch.stack(me), torch.stack(op), mask, torch.tensor(opp), [len(o) for o in opp]), real, used


# Synthetic training data -------------------------------------------------------------------------


def build_synthetic_dataset(
    n: int,
    n_target_synthetic: int = 8,
    n_target_library: int = 4,
    seed: int = 0,
    device: torch.device | str = "cpu",
    chunk: int = 8192,
) -> dict:
    """Records of n synthetic strategies: six probe matches and target matches against random synthetic
    and library strategies (target_library holds the library index, -1 for a synthetic opponent)."""
    pop = sample_population(n, seed)
    opp_pop = sample_population(n, seed + 7919)
    probes = probe_population()
    g = torch.Generator(device=device).manual_seed(seed)
    gc = torch.Generator().manual_seed(seed + 1)
    ctx_me = torch.zeros(n, len(PROBES), TURNS, dtype=torch.int8)
    ctx_op = torch.zeros_like(ctx_me)
    R = n_target_synthetic + n_target_library
    tgt_me = torch.zeros(n, R, TURNS, dtype=torch.int8)
    tgt_op = torch.zeros_like(tgt_me)
    tgt_lib = torch.full((n, R), -1, dtype=torch.long)
    t0 = time.time()
    for a in range(0, n, chunk):
        rows = torch.arange(a, min(n, a + chunk))
        b = len(rows)
        for k in range(len(PROBES)):
            A, B = play(
                SyntheticPlayer(pop, rows), SyntheticPlayer(probes, torch.full((b,), k)), b, device=device, generator=g
            )
            ctx_me[rows, k] = A.cpu()
            ctx_op[rows, k] = B.cpu()
        for r in range(n_target_synthetic):
            opp = torch.randint(0, n, (b,), generator=gc)
            A, B = play(SyntheticPlayer(pop, rows), SyntheticPlayer(opp_pop, opp), b, device=device, generator=g)
            tgt_me[rows, r] = A.cpu()
            tgt_op[rows, r] = B.cpu()
    logger.info("synthetic probes and synthetic targets: %.0fs", time.time() - t0)
    if n_target_library > 0:
        lib = torch.randint(0, LIBRARY_SIZE, (n, n_target_library), generator=gc)
        seeds = torch.randint(0, 2**31 - 1, (n, n_target_library), generator=gc)
        tgt_lib[:, n_target_synthetic:] = lib
        all_rows = torch.arange(n).repeat_interleave(n_target_library)
        lib_flat, seed_flat = lib.reshape(-1), seeds.reshape(-1)
        for a in range(0, len(all_rows), chunk):
            sl = slice(a, a + chunk)
            rows = all_rows[sl]
            b = len(rows)
            A, B = play(
                SyntheticPlayer(pop, rows), LibraryPlayer(lib_flat[sl], seed_flat[sl]), b, device=device, generator=g
            )
            col = torch.arange(a, a + b) % n_target_library + n_target_synthetic
            tgt_me[rows, col] = A.cpu()
            tgt_op[rows, col] = B.cpu()
            logger.info("library targets %d/%d  %.0fs", a + b, len(all_rows), time.time() - t0)
    return dict(ctx_me=ctx_me, ctx_op=ctx_op, tgt_me=tgt_me, tgt_op=tgt_op, tgt_lib=tgt_lib, params=pop, seed=seed)


def synthetic_dataset(
    directory: str,
    n: int,
    n_target_synthetic: int,
    n_target_library: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> dict:
    """build_synthetic_dataset, cached in `directory`."""
    path = os.path.join(directory, f"synth_n{n}_t{n_target_synthetic}_{n_target_library}_s{seed}.pt")
    if os.path.exists(path):
        logger.info("loaded %s", path)
        return torch.load(path)
    t0 = time.time()
    data = build_synthetic_dataset(n, n_target_synthetic, n_target_library, seed=seed, device=device)
    os.makedirs(directory, exist_ok=True)
    torch.save(data, path)
    logger.info("saved %s (%.0fs)", path, time.time() - t0)
    return data


class IPDData:
    """Training batches for a reader.

    Library strategies of `library_train` give their probe records from the round robin and targets from
    their matches against other training library strategies (probes excluded). Every synthetic strategy
    gives its records and targets, without targets against held-out library strategies.
    """

    def __init__(
        self,
        synthetic: dict,
        lib: Library,
        library_train: Sequence[int],
        device: torch.device | str = "cpu",
        library_fraction: float = 0.25,
    ):
        self.device, self.library_fraction = device, library_fraction
        n_lib = lib.A.shape[0]
        self.probe_idx = lib.probe_idx
        self.library_train = torch.as_tensor(sorted(library_train), dtype=torch.long)
        test = torch.ones(n_lib, dtype=torch.bool)
        test[self.library_train] = False
        self.lib_A, self.lib_B = lib.A.to(device), lib.B.to(device)
        pi = torch.tensor(self.probe_idx)
        self.lib_ctx_me = lib.A[:, pi].to(device)
        self.lib_ctx_op = lib.B[:, pi].to(device)
        mask = torch.ones(n_lib, len(PROBES), dtype=torch.bool)
        for k, p in enumerate(self.probe_idx):
            mask[p, k] = False  # a probe is not read from its match with itself
        self.lib_ctx_mask = mask.to(device)
        allow = torch.zeros(n_lib, n_lib, dtype=torch.bool)
        allow[:, self.library_train] = True
        allow[:, pi] = False
        allow.fill_diagonal_(False)
        self.lib_allow = allow.float().to(device)
        self.syn = {k: v.to(device) for k, v in synthetic.items() if k in ("ctx_me", "ctx_op", "tgt_me", "tgt_op")}
        tl = synthetic["tgt_lib"]
        self.syn_allow = ((tl < 0) | ~test[tl.clamp(min=0)]).float().to(device)
        self.n_syn = synthetic["ctx_me"].shape[0]

    def batch(self, n: int, k: int, n_targets: int, generator: torch.Generator) -> dict:
        """n strategies, k probe records each (a random subset of the six), n_targets target matches each."""
        dev = self.device
        n_lib = int(round(n * self.library_fraction))
        n_syn = n - n_lib
        li = self.library_train[torch.randint(0, len(self.library_train), (n_lib,), generator=generator)].to(dev)
        si = torch.randint(0, self.n_syn, (n_syn,), generator=generator).to(dev)
        cm = torch.cat([self.lib_ctx_me[li], self.syn["ctx_me"][si]], 0)
        co = torch.cat([self.lib_ctx_op[li], self.syn["ctx_op"][si]], 0)
        mask = torch.cat([self.lib_ctx_mask[li], torch.ones(n_syn, len(PROBES), dtype=torch.bool, device=dev)], 0)
        # k random probe slots, valid ones first (a probe's own slot is only padding, masked)
        order = torch.argsort(torch.rand(n, len(PROBES), generator=generator).to(dev) + 2.0 * (~mask).float(), 1)[:, :k]

        def take(x):
            return x.gather(1, order.view(n, k, *([1] * (x.dim() - 2))).expand(n, k, *x.shape[2:]))

        cm, co, mask = take(cm), take(co), take(mask)
        gl = torch.Generator(device=dev)
        gl.manual_seed(int(torch.randint(0, 2**62, (1,), generator=generator)))
        if n_lib:
            jl = torch.multinomial(self.lib_allow[li], n_targets, replacement=False, generator=gl)
        else:
            jl = torch.zeros(0, n_targets, dtype=torch.long, device=dev)
        rs = torch.multinomial(self.syn_allow[si], n_targets, replacement=True, generator=gl)
        tm = torch.cat([self.lib_A[li[:, None], jl], self.syn["tgt_me"][si[:, None], rs]], 0)
        to = torch.cat([self.lib_B[li[:, None], jl], self.syn["tgt_op"][si[:, None], rs]], 0)
        return dict(ctx_me=cm, ctx_op=co, ctx_mask=mask, tgt_me=tm, tgt_op=to, syn_rows=si, n_lib=n_lib, lib_rows=li)
