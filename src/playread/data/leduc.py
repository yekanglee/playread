"""The Leduc evaluation protocol: population split, records, imitation targets, exact truth and scores.

A record of a strategy is k sampled hands, from seat j % 2 in hand j, against the probe panel (regime
"probe") or against uniform pool opponents (regime "pool"). Every recorded decision is kept as an
(information state, action) pair, at most L per hand. Budget k reads the first k hands of one sampled
sequence, so the budgets are nested and every method receives the identical arrays.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from playread.evaluation.metrics import mae, spearman
from playread.games.leduc import LeducTree, exploitabilities
from playread.strategies.leduc import build_population, heldout_mixture, probe_tables, test_tables

Record = dict[str, np.ndarray]
REGIMES = ("probe", "pool")
N_PROBE_TOKEN = 7  # the six probes and one token for an unnamed pool opponent
BUDGETS = (1, 4, 16, 64)
EXTRA_HANDS = 32  # training records hold this many hands beyond the largest budget, for held-out likelihood
TRAIN_RECORD_SEED, TEST_RECORD_SEED, TARGET_SEED = 1000, 2000, 3000
HELDOUT_SETS = ("mlp", "mixed")


def build_records(
    tree: LeducTree,
    tables: np.ndarray,
    opponents: np.ndarray,
    n_hands: int,
    seed: int,
    mode: str = "probe",
    ids: Sequence[int] | None = None,
    log: Callable[[str], None] | None = None,
) -> Record:
    """Records of every table as arrays: info, action, mask [n, n_hands, L]; probe, seat [n, n_hands].

    The hands of table r are drawn from default_rng([seed, ids[r]]) (ids default to the row numbers).
    In regime "pool" every hand carries the same opponent token.
    """
    ids = range(len(tables)) if ids is None else ids
    n, L = len(tables), tree.L
    info = np.zeros((n, n_hands, L), np.int64)
    action = np.zeros((n, n_hands, L), np.int64)
    mask = np.zeros((n, n_hands, L), bool)
    probe = np.zeros((n, n_hands), np.int64)
    seat = np.zeros((n, n_hands), np.int64)
    opponents = [p.tolist() for p in opponents]
    t0 = time.time()
    for r, i in enumerate(ids):
        hands = tree.sample_record(tables[r].tolist(), opponents, n_hands, np.random.default_rng([seed, i]), mode)
        for j, (p, s, steps, _) in enumerate(hands):
            probe[r, j] = p if p >= 0 else N_PROBE_TOKEN - 1
            seat[r, j] = s
            for q, (state, a) in enumerate(steps[:L]):
                info[r, j, q] = state
                action[r, j, q] = a
                mask[r, j, q] = True
        if log and (r + 1) % 1000 == 0:
            log(f"  records {r + 1}/{n} ({time.time() - t0:.0f}s)")
    return dict(info=info, action=action, mask=mask, probe=probe, seat=seat)


def counts_from_records(tree: LeducTree, record: Record, rows: Sequence[int], k: int) -> np.ndarray:
    """Action counts over the information states in the first k hands of each record: [len(rows), S, A]."""
    c = np.zeros((len(rows), tree.S, tree.A))
    for r, i in enumerate(rows):
        m = record["mask"][i, :k]
        np.add.at(c[r], (record["info"][i, :k][m], record["action"][i, :k][m]), 1.0)
    return c


def record_signature(record: Record, k: int, rows: Sequence[int] | None = None) -> str:
    """md5 of the (state, action, mask) arrays of the first k hands, to check that runs read the same hands."""
    rows = slice(None) if rows is None else rows
    parts = (record[key][rows, :k].tobytes() for key in ("info", "action", "mask"))
    return hashlib.md5(b"".join(parts)).hexdigest()[:12]


def record_stats(tree: LeducTree, record: Record, k: int) -> tuple[float, float]:
    """Mean recorded decisions per strategy and mean distinct information states reached, at budget k."""
    m = record["mask"][:, :k]
    states = [len(np.unique(record["info"][i, :k][m[i]])) for i in range(len(m))]
    return float(m.sum((1, 2)).mean()), float(np.mean(states))


def on_policy_states(
    tree: LeducTree, tables: np.ndarray, pool: np.ndarray, n_hands: int, seed: int
) -> dict[int, np.ndarray]:
    """Information states each strategy reaches in n_hands hands against uniform pool opponents."""
    opponents = [p.tolist() for p in pool]
    out = {}
    for i in range(len(tables)):
        s = tree.sample_states(tables[i].tolist(), opponents, n_hands, np.random.default_rng([seed, i]))
        out[i] = np.array(s if s else [0], np.int64)
    return out


@dataclass
class LeducSplit:
    """Training population, opponent pool and probe panel of one population seed."""

    tree: LeducTree
    tables: np.ndarray
    prov: list[tuple]
    pool_rows: list[int]
    val_rows: list[int]
    fit_rows: list[int]
    probes: np.ndarray
    probe_names: list[str]
    seed: int

    @property
    def pool(self) -> np.ndarray:
        return self.tables[self.pool_rows]

    @property
    def popmean(self) -> np.ndarray:
        return self.tables[self.fit_rows].mean(0)

    def opponents(self, regime: str) -> np.ndarray:
        return self.probes if regime == "probe" else self.pool

    def train_records(self, tables: np.ndarray, kmax: int) -> dict[str, Record]:
        """Records of the training strategies in both regimes, with EXTRA_HANDS beyond kmax."""
        seed = TRAIN_RECORD_SEED + self.seed
        return {m: build_records(self.tree, tables, self.opponents(m), kmax + EXTRA_HANDS, seed, m) for m in REGIMES}

    def test_records(self, tables: np.ndarray, kmax: int, index: int) -> dict[str, Record]:
        """Records of a held-out set; `index` numbers the held-out sets (mlp 0, mixed 1, algorithms 2)."""
        seed = TEST_RECORD_SEED + self.seed + 37 * index
        return {m: build_records(self.tree, tables, self.opponents(m), kmax, seed, m) for m in REGIMES}

    def targets(self, tables: np.ndarray, n_hands: int) -> dict[int, np.ndarray]:
        return on_policy_states(self.tree, tables, self.pool, n_hands, TARGET_SEED + self.seed)


def build_split(
    tree: LeducTree,
    n_base: int = 2400,
    n_temp: int = 600,
    n_mix: int = 600,
    n_br: int = 200,
    n_val: int = 100,
    n_opp: int = 100,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> LeducSplit:
    tables, prov, pool_rows, val_rows = build_population(tree, n_base, n_temp, n_mix, n_br, n_val, seed=seed, log=log)
    val = set(val_rows)
    probes, names = probe_tables(tree)
    return LeducSplit(
        tree=tree, tables=tables, prov=prov, pool_rows=pool_rows[:n_opp], val_rows=val_rows,
        fit_rows=[i for i in range(len(tables)) if i not in val], probes=probes, probe_names=names, seed=seed,
    )  # fmt: skip


def heldout_sets(
    tree: LeducTree, n_test: int = 200, seed: int = 0, log: Callable[[str], None] = print
) -> dict[str, tuple[np.ndarray, list[tuple]]]:
    """The mlp set (random networks) and the mixed set (the four population families), in this order."""
    return {"mlp": test_tables(tree, n_test), "mixed": heldout_mixture(tree, n_test // 4, seed=seed, log=log)}


def rank_correlation(x, y) -> float:
    return float(spearman(np.asarray(x)[None], np.asarray(y)[None])[0])


def score_tables(
    tree: LeducTree,
    tables: np.ndarray,
    truth: np.ndarray,
    pool: np.ndarray,
    expl_read: np.ndarray,
    device="cpu",
) -> dict[str, np.ndarray]:
    """Per strategy: payoff Spearman and MAE of the read tables against the exact margins over the pool,
    next to the read tables' exploitability."""
    pred = tree.margins(tables, pool, device=device)
    return dict(spearman=spearman(pred, truth), mae=mae(pred, truth), expl_read=expl_read)


def reach_weights(tree: LeducTree, tables: np.ndarray, opponent: np.ndarray, device="cpu") -> np.ndarray:
    """Normalised reach of every information state for each table against one opponent: [n, S]."""
    w = tree.state_reach(tables, opponent, device)
    return w / w.sum(1, keepdims=True)


def table_distances(tree: LeducTree, reads: np.ndarray, true: np.ndarray, reach: np.ndarray) -> dict[str, np.ndarray]:
    """Total-variation distance of each read table from the true one, uniform and reach-weighted."""
    tv = 0.5 * np.abs(reads - true).sum(-1)
    return dict(tv_uniform=tv.mean(1), tv_reach=(tv * reach).sum(1))


def exact_truth(
    tree: LeducTree, tables: np.ndarray, pool: np.ndarray, workers: int = 8, device="cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Exact margins over the pool and OpenSpiel exploitability of each strategy."""
    return tree.margins(tables, pool, device=device), exploitabilities(tables, workers)
