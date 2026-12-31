"""Leduc strategies as tables over the information states.

Random networks follow Wang et al. (2026): an MLP over the information-state tensor with orthogonal
weights of large gain and random final biases, which makes the strategies behaviorally diverse. The
training population adds temperature variants, two-network mixtures and smoothed best responses. The
second part produces strategies with equilibrium-finding algorithms at given checkpoints.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Callable, Sequence

import numpy as np
import pyspiel
import torch
import torch.nn as nn
from open_spiel.python import policy as ospolicy
from open_spiel.python.algorithms import best_response as osbr
from open_spiel.python.algorithms import (
    cfr,
    discounted_cfr,
    external_sampling_mccfr,
    fictitious_play,
    mccfr,
    outcome_sampling_mccfr,
)
from open_spiel.python.algorithms import exploitability as osexpl

from playread.games.leduc import CALL, FOLD, GAME, RAISE, LeducTree, normalise

TEMPERATURES = (0.35, 0.6, 1.8, 4.0)
PROBE_NAMES = ("call", "raise", "tight", "loose")


def random_network(n_in: int, n_out: int, hidden: int = 64, gain: float = 2.2, seed: int = 0) -> nn.Sequential:
    """Logits of a random strategy over the information-state tensor."""
    g = torch.Generator().manual_seed(seed)
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, n_out))
    with torch.no_grad():
        for m in net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=gain, generator=g)
                m.bias.zero_()
        net[-1].bias.copy_(torch.randn(n_out, generator=g))
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def mlp_tables(tree: LeducTree, seeds: Sequence[int], hidden: int = 64, gain: float = 2.2, temp: float = 1.0):
    """Tables of random-network strategies, optionally at another softmax temperature: [len(seeds), S, A]."""
    X, M = torch.tensor(tree.X), torch.tensor(tree.mask)
    out = np.zeros((len(seeds), tree.S, tree.A))
    with torch.no_grad():
        for i, s in enumerate(seeds):
            logits = random_network(tree.X.shape[1], tree.A, hidden, gain, int(s))(X).double() / temp
            out[i] = torch.softmax(logits.masked_fill(~M, -1e30), -1).numpy()
    return out


def probe_tables(tree: LeducTree, extra_seeds: Sequence[int] = (2500, 2501)) -> tuple[np.ndarray, list[str]]:
    """The probe panel: always call, always raise, a tight folder, a loose raiser, and two random networks
    whose seeds lie outside the population, the opponent pool and both held-out sets."""
    S, A, m = tree.S, tree.A, tree.mask
    call = np.zeros((S, A))
    call[:, CALL] = 1.0
    raise_ = np.zeros((S, A))
    raise_[:, RAISE] = m[:, RAISE]
    raise_[~m[:, RAISE], CALL] = 1.0
    tight = np.zeros((S, A))
    tight[m[:, FOLD], FOLD] = 0.85
    tight[m[:, FOLD], CALL] = 0.15
    tight[~m[:, FOLD], CALL] = 1.0
    loose = np.zeros((S, A))
    loose[m[:, RAISE], RAISE] = 0.6
    loose[m[:, RAISE], CALL] = 0.4
    loose[~m[:, RAISE], CALL] = 1.0
    tables = [normalise(t, m) for t in (call, raise_, tight, loose)]
    tables += list(mlp_tables(tree, list(extra_seeds)))
    return np.stack(tables), [*PROBE_NAMES, *(f"mlp{s}" for s in extra_seeds)]


def smoothed_best_response(tree: LeducTree, table: np.ndarray, eps: float) -> np.ndarray:
    """Best response mixed with uniform play, so that a record can identify it."""
    raw = tree.best_response_table(table)
    return normalise((1 - eps) * raw + eps * tree.mask / tree.mask.sum(-1, keepdims=True), tree.mask)


def _derived(tree, base, first_seed, n_temp, n_mix, n_br, rng):
    """Temperature variants, mixtures and smoothed best responses of the strategies in `base`."""
    tables, prov = [], []
    if n_temp:
        src, temp = rng.choice(len(base), n_temp), rng.choice(TEMPERATURES, n_temp)
        tables.append(np.stack([mlp_tables(tree, [first_seed + int(s)], temp=float(t))[0] for s, t in zip(src, temp)]))
        prov += [("temp", first_seed + int(s), float(t)) for s, t in zip(src, temp)]
    if n_mix:
        a, b, w = rng.choice(len(base), n_mix), rng.choice(len(base), n_mix), rng.uniform(0.2, 0.8, n_mix)
        tables.append(
            np.stack([normalise(w[i] * base[a[i]] + (1 - w[i]) * base[b[i]], tree.mask) for i in range(n_mix)])
        )
        prov += [("mix", first_seed + int(a[i]), first_seed + int(b[i]), float(w[i])) for i in range(n_mix)]
    if n_br:
        target = rng.choice(len(base), n_br)
        tables.append(np.stack([smoothed_best_response(tree, base[s], float(rng.uniform(0.02, 0.25))) for s in target]))
        prov += [("br", first_seed + int(s)) for s in target]
    return tables, prov


def build_population(
    tree: LeducTree,
    n_base: int = 2400,
    n_temp: int = 600,
    n_mix: int = 600,
    n_br: int = 200,
    n_val: int = 100,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, list[tuple], list[int], list[int]]:
    """Training population: random networks (seeds 0..n_base-1), temperature variants, two-network
    mixtures, smoothed best responses to random members, and n_val validation networks.

    Returns the tables, their provenance, the opponent-pool rows (the first 100 networks) and the
    validation rows.
    """
    rng = np.random.default_rng(seed)
    base = mlp_tables(tree, list(range(n_base)))
    t = time.time()
    derived, derived_prov = _derived(tree, base, 0, n_temp, n_mix, n_br, rng)
    if n_br:
        log(f"  {n_br} best-response strategies in {time.time() - t:.0f}s")
    val_seeds = list(range(n_base + 400, n_base + 400 + n_val))
    tables = np.concatenate([base, *derived, mlp_tables(tree, val_seeds)])
    prov = [("mlp", s) for s in range(n_base)] + derived_prov + [("mlp", s) for s in val_seeds]
    n = len(tables) - n_val
    return tables, prov, list(range(100)), list(range(n, n + n_val))


def test_tables(tree: LeducTree, n_test: int = 200, first_seed: int = 100000) -> tuple[np.ndarray, list[tuple]]:
    """The mlp held-out set: random networks from a seed range the population never touches."""
    seeds = list(range(first_seed, first_seed + n_test))
    return mlp_tables(tree, seeds), [("mlp", s) for s in seeds]


def heldout_mixture(
    tree: LeducTree, n_each: int = 50, first_seed: int = 200000, seed: int = 0, log: Callable[[str], None] = print
) -> tuple[np.ndarray, list[tuple]]:
    """The mixed held-out set: the four families of the population in equal parts, from their own seeds."""
    rng = np.random.default_rng(seed)
    base = mlp_tables(tree, list(range(first_seed, first_seed + 2 * n_each)))
    t = time.time()
    derived, derived_prov = _derived(tree, base, first_seed, n_each, n_each, n_each, rng)
    log(f"  held-out mixture: {n_each} each of mlp, temp, mix, br ({time.time() - t:.0f}s)")
    prov = [("mlp", first_seed + i) for i in range(n_each)] + derived_prov
    return np.concatenate([base[:n_each], *derived]), prov


# strategies produced by learning algorithms
SOLVER_FAMILIES = ("cfr", "cfr+", "dcfr", "lcfr", "es-mccfr", "os-mccfr", "xfp", "br-pool")
_CFR = {"cfr": cfr.CFRSolver, "cfr+": cfr.CFRPlusSolver, "dcfr": discounted_cfr.DCFRSolver,
        "lcfr": discounted_cfr.LCFRSolver}  # fmt: skip


class MCCFRCurrent(ospolicy.Policy):
    """Current iterate of an MCCFR solver: regret matching on its cumulative regrets. An information state
    the solver has never visited returns uniform, as the solver's own initialisation does."""

    def __init__(self, game, solver):
        super().__init__(game, list(range(game.num_players())))
        self._solver = solver

    def action_probabilities(self, state, player_id=None):
        player_id = state.current_player() if player_id is None else player_id
        legal = state.legal_actions()
        info = self._solver._infostates.get(state.information_state_string(player_id))
        if info is None:
            return {a: 1.0 / len(legal) for a in legal}
        p = self._solver._regret_matching(info[mccfr.REGRET_INDEX], len(legal))
        return {legal[i]: float(p[i]) for i in range(len(legal))}


class JointBestResponse(ospolicy.Policy):
    """Exact best response to `opponent` in both seats, as one policy."""

    def __init__(self, game, opponent):
        super().__init__(game, [0, 1])
        self._br = [osbr.BestResponsePolicy(game, p, opponent) for p in (0, 1)]

    def action_probabilities(self, state, player_id=None):
        player_id = state.current_player() if player_id is None else player_id
        a = self._br[player_id].best_response_action(state.information_state_string(player_id))
        return {b: (1.0 if b == a else 0.0) for b in state.legal_actions()}


def policy_to_table(policy, states, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Query a policy at a representative state of every information state, rows in LeducTree order.
    Returns the table and what the raw output looked like before renormalisation."""
    raw = np.zeros(mask.shape)
    illegal, missing, low = 0.0, 0, 0.0
    for i, st in enumerate(states):
        probs = policy.action_probabilities(st, st.current_player())
        legal = set(st.legal_actions())
        for a, p in probs.items():
            p = float(p)
            low = min(low, p)
            if a in legal:
                raw[i, a] = p
            else:
                illegal = max(illegal, abs(p))
        missing += sum(a not in probs for a in legal)
    diag = dict(illegal=illegal, missing=missing, min_prob=low, sum_err=float(np.abs(raw.sum(-1) - 1).max()),
                finite=bool(np.isfinite(raw).all()))  # fmt: skip
    return normalise(raw, mask), diag


def solver_strategies(family: str, seed: int, checkpoints: Sequence[int], pool: np.ndarray | None = None) -> list[dict]:
    """Run one algorithm and convert its average and current iterate at every checkpoint.

    cfr, cfr+, dcfr, lcfr: alternating-update CFR variants (discounted CFR with alpha 3/2, beta 0, gamma 2).
    es-mccfr, os-mccfr: external- and outcome-sampling MCCFR, seeded through numpy's global stream.
    xfp: extensive-form fictitious play, average and best-response iterate.
    br-pool: exact best responses to pool[j]; the checkpoints are the pool indices j.
    Each record carries the table, OpenSpiel's exploitability of the original policy object and the
    conversion diagnostics.
    """
    game = pyspiel.load_game(GAME)
    tabular = ospolicy.TabularPolicy(game)
    tree = LeducTree(GAME)
    assert dict(tabular.state_lookup) == tree.lookup, "information-state indexing differs from LeducTree"
    mask = np.array(tabular.legal_actions_mask, dtype=bool)
    assert (mask == tree.mask).all()
    states = tabular.states
    for i, st in enumerate(states):
        assert tree.lookup[st.information_state_string(st.current_player())] == i
        assert sorted(st.legal_actions()) == np.nonzero(mask[i])[0].tolist()
    out, t0 = [], time.time()

    def emit(it, kind, policy, direct=None):
        table, diag = policy_to_table(policy, states, mask)
        rec = dict(family=family, seed=int(seed), it=int(it), kind=kind, tab=table,
                   expl_orig=float(osexpl.exploitability(game, policy)), secs=time.time() - t0, **diag)  # fmt: skip
        if direct is not None:
            rec["direct_diff"] = float(np.abs(table - direct).max())
        out.append(rec)

    if family in _CFR:
        solver, t = _CFR[family](game), 0
        for c in checkpoints:
            while t < c:
                solver.evaluate_and_update_policy()
                t += 1
            avg = solver.average_policy()
            emit(c, "avg", avg, np.array(avg.action_probability_array, dtype=np.float64))
            cur = solver.current_policy()
            emit(c, "cur", cur, np.array(cur.action_probability_array, dtype=np.float64))
    elif family in ("es-mccfr", "os-mccfr"):
        np.random.seed(seed)  # both solvers draw from numpy's global stream
        solver = (external_sampling_mccfr.ExternalSamplingSolver(game) if family == "es-mccfr"
                  else outcome_sampling_mccfr.OutcomeSamplingSolver(game))  # fmt: skip
        t = 0
        for c in checkpoints:
            while t < c:
                solver.iteration()
                t += 1
            emit(c, "avg", solver.average_policy())
            emit(c, "cur", MCCFRCurrent(game, solver))
    elif family == "xfp":
        solver, t = fictitious_play.XFPSolver(game), 0
        for c in checkpoints:
            while t < c:
                solver.iteration()
                t += 1
            emit(c, "avg", solver.average_policy())
            best = {0: solver._best_responses[0], 1: solver._best_responses[1]}
            emit(c, "cur", fictitious_play.JointPolicy(game, best))
    elif family == "br-pool":
        for j in checkpoints:
            opponent = ospolicy.TabularPolicy(game)
            opponent.action_probability_array = np.array(pool[j], dtype=np.float64)
            emit(j, "br", JointBestResponse(game, opponent), tree.best_response_table(pool[j]))
    else:
        raise ValueError(family)
    return out


def _run_solver(job: tuple) -> list[dict]:
    return solver_strategies(*job)


def run_solvers(jobs: Sequence[tuple], workers: int, log: Callable[[str], None] = print) -> list[dict]:
    """Run (family, seed, checkpoints[, pool]) jobs on forked workers. Returns every strategy, sorted by
    family (SOLVER_FAMILIES order), seed, checkpoint and iterate."""
    out = []
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for res in pool.imap_unordered(_run_solver, jobs):
            out += res
            first, last = res[0], res[-1]
            log(f"  {first['family']:>8} seed {first['seed']}: {len(res)} strategies up to {last['it']} after "
                f"{last['secs']:.0f}s, exploitability {first['expl_orig']:.3f} -> {last['expl_orig']:.4f}")  # fmt: skip
    order = {f: i for i, f in enumerate(SOLVER_FAMILIES)}
    out.sort(key=lambda r: (order[r["family"]], r["seed"], r["it"], r["kind"]))
    return out


def solver_key(rec: dict) -> tuple:
    return rec["family"], rec["seed"], rec["it"], rec["kind"]


def drop_duplicates(tables: np.ndarray, tol: float = 1e-12) -> tuple[list[int], list[tuple[int, int]]]:
    """Indices of the first occurrence of every table (max-abs distance below tol counts as equal), and the
    dropped (index, kept index) pairs."""
    keep, dropped = [], []
    for i in range(len(tables)):
        dup = next((j for j in keep if np.abs(tables[j] - tables[i]).max() < tol), None)
        if dup is None:
            keep.append(i)
        else:
            dropped.append((i, dup))
    return keep, dropped


def nearest_maxabs(ref: np.ndarray, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every table: the max-abs distance to the closest row of ref, and that row."""
    best, arg = np.full(len(tables), np.inf), np.zeros(len(tables), np.int64)
    chunk = max(1, int(2.5e7 // max(1, tables[0].size * len(tables))))  # about 200 MB of float64 per block
    for a in range(0, len(ref), chunk):
        d = np.abs(ref[a : a + chunk, None] - tables[None]).reshape(min(chunk, len(ref) - a), len(tables), -1).max(-1)
        j = d.argmin(0)
        v = d[j, np.arange(len(tables))]
        better = v < best
        best[better], arg[better] = v[better], a + j[better]
    return best, arg


def nearest_tv(ref: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """For every table: the smallest mean (over information states) total-variation distance to a row of ref."""
    best = np.full(len(tables), np.inf)
    chunk = max(1, int(2.5e7 // max(1, tables[0].size * len(tables))))
    for a in range(0, len(ref), chunk):
        best = np.minimum(best, 0.5 * np.abs(ref[a : a + chunk, None] - tables[None]).sum(-1).mean(-1).min(0))
    return best


def solver_additions(
    tables: np.ndarray, meta: Sequence[dict], heldout_rows: Sequence[int], exclude: Sequence[str]
) -> list[int]:
    """Rows that a population held out from the families in `exclude` may add: every family except those and
    br-pool, minus strategies numerically identical (max-abs < 1e-6) to a held-out strategy of an excluded
    family or br-pool, minus exact duplicates."""
    out = set(exclude) | {"br-pool"}
    ref = [i for i in heldout_rows if meta[i]["family"] in out]
    cand = [i for i, m in enumerate(meta) if m["family"] not in out]
    d, _ = nearest_maxabs(tables[ref], tables[cand])
    seen, add = set(), []
    for i in (c for c, dist in zip(cand, d) if dist >= 1e-6):
        h = np.round(tables[i], 10).tobytes()
        if h not in seen:
            seen.add(h)
            add.append(i)
    return add
