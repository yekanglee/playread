"""Leduc hold'em through OpenSpiel, with exact payoffs from the sequence form.

A strategy is a table [S, A] over the 936 information states. The game tree is walked once into its 5520
terminals, each with its chance probability, its return and the two players' sequences of (information
state, action). The expected return of a pair of tables is then sum_t c_t r_t rho_0(t) rho_1(t), one matrix
product over whole batches of tables. OpenSpiel's expected_game_score takes 54 ms per pair, which is far
too slow for the payoff grids of the experiments, and `LeducTree.verify_sequence_form` checks the two agree.

Leduc has perfect recall and the information-state string holds the whole betting history, so the
player's own earlier decision points in a hand are determined by the information state alone. `prefix`
stores that chain for every information state; the reader replays it as the live hand.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Sequence

import numpy as np
import pyspiel
import torch
from open_spiel.python import policy as ospolicy
from open_spiel.python.algorithms import best_response, expected_game_score, exploitability

GAME = "leduc_poker"
FOLD, CALL, RAISE = 0, 1, 2
CHANCE, DECISION, TERMINAL = 0, 1, 2


def normalise(table, mask: np.ndarray) -> np.ndarray:
    """Zero the illegal actions and renormalise; one table [S, A] or a batch [n, S, A]."""
    t = np.asarray(table, dtype=np.float64) * mask
    return t / np.clip(t.sum(-1, keepdims=True), 1e-300, None)


class LeducTree:
    """Static structure of Leduc: information states, their tensors and legal actions, the prefix chain of
    every information state, the sequence-form terminals, the decision nodes with their reach weights, and
    a navigable tree for sampling hands.

    Sequences are flat indices state * A + action; `pad` = S * A marks an empty slot and indexes an extra
    column of ones in `realization`.
    """

    def __init__(self, game_name: str = GAME):
        self.game = pyspiel.load_game(game_name)
        tabular = ospolicy.TabularPolicy(self.game)
        self.S = len(tabular.states)
        self.A = self.game.num_distinct_actions()
        self.lookup = dict(tabular.state_lookup)
        self.X = np.array([s.information_state_tensor() for s in tabular.states], dtype=np.float32)
        self.mask = np.array(tabular.legal_actions_mask, dtype=bool)
        self.owner = np.array([s.current_player() for s in tabular.states], dtype=np.int64)
        self.legal = [np.nonzero(self.mask[s])[0].tolist() for s in range(self.S)]
        self.pad = self.S * self.A

        # navigable tree, one entry per node
        self.kind, self.player, self.info, self.actions, self.cum_prob, self.children, self.return0 = (
            [], [], [], [], [], [], []
        )  # fmt: skip
        terminals, decisions, prefix = [], [], {}
        self._walk(self.game.new_initial_state(), 1.0, [], [], [], [], terminals, decisions, prefix)
        self.n_nodes = len(self.kind)
        assert len(prefix) == self.S, f"{len(prefix)} of {self.S} information states have a prefix chain"

        # sequence form: terminal t has weight chance * return and the sequences of both players
        n_t = self.n_terminals = len(terminals)
        depth = max(max(len(t[2]) for t in terminals), max(len(t[3]) for t in terminals))
        self.term_seq0 = np.full((n_t, depth), self.pad, np.int64)
        self.term_seq1 = np.full((n_t, depth), self.pad, np.int64)
        self.term_weight = np.zeros(n_t)
        for i, (chance, ret, seq0, seq1) in enumerate(terminals):
            self.term_seq0[i, : len(seq0)] = seq0
            self.term_seq1[i, : len(seq1)] = seq1
            self.term_weight[i] = chance * ret

        # own-decision chain of every information state, padded by repeating its last state
        self.L = max(len(v) for v in prefix.values())
        self.prefix = np.zeros((self.S, self.L), np.int64)
        self.prefix_len = np.zeros(self.S, np.int64)
        for s, chain in prefix.items():
            self.prefix[s, : len(chain)] = chain
            self.prefix[s, len(chain) :] = chain[-1]
            self.prefix_len[s] = len(chain)

        # decision nodes: information state, chance reach, player, and both players' sequences
        self.node_info = np.array([x[0] for x in decisions], np.int64)
        self.node_chance = np.array([x[1] for x in decisions])
        self.node_player = np.array([x[2] for x in decisions], np.int64)
        width = max(max(len(x[3]) for x in decisions), max(len(x[4]) for x in decisions), 1)
        self.node_seq0 = np.full((len(decisions), width), self.pad, np.int64)
        self.node_seq1 = np.full((len(decisions), width), self.pad, np.int64)
        for i, x in enumerate(decisions):
            self.node_seq0[i, : len(x[3])] = x[3]
            self.node_seq1[i, : len(x[4])] = x[4]
        self._state_strings = {v: k for k, v in self.lookup.items()}

    def _walk(self, st, chance, seq0, seq1, own0, own1, terminals, decisions, prefix) -> int:
        me = len(self.kind)
        self.kind.append(TERMINAL if st.is_terminal() else (CHANCE if st.is_chance_node() else DECISION))
        self.player.append(-1)
        self.info.append(-1)
        self.actions.append(None)
        self.cum_prob.append(None)
        self.children.append(None)
        self.return0.append(0.0)
        if st.is_terminal():
            self.return0[me] = st.returns()[0]
            terminals.append((chance, st.returns()[0], tuple(seq0), tuple(seq1)))
            return me
        if st.is_chance_node():
            outcomes = st.chance_outcomes()
            acc, cum = 0.0, []
            for _, p in outcomes:
                acc += p
                cum.append(acc)
            kids = []
            for a, p in outcomes:
                child = st.clone()
                child.apply_action(a)
                kids.append(self._walk(child, chance * p, seq0, seq1, own0, own1, terminals, decisions, prefix))
            self.actions[me] = [int(a) for a, _ in outcomes]
            self.cum_prob[me] = cum
            self.children[me] = kids
            return me
        pl = st.current_player()
        i = self.lookup[st.information_state_string()]
        own = own0 if pl == 0 else own1
        chain = (*own, i)
        assert prefix.setdefault(i, chain) == chain, "perfect recall violated"
        decisions.append((i, chance, pl, tuple(seq0), tuple(seq1)))
        self.player[me] = pl
        self.info[me] = i
        legal = st.legal_actions()
        kids = []
        for a in legal:
            child = st.clone()
            child.apply_action(a)
            f = i * self.A + a
            if pl == 0:
                kids.append(self._walk(child, chance, [*seq0, f], seq1, [*own, i], own1, terminals, decisions, prefix))
            else:
                kids.append(self._walk(child, chance, seq0, [*seq1, f], own0, [*own, i], terminals, decisions, prefix))
        self.actions[me] = [int(a) for a in legal]
        self.children[me] = kids
        return me

    # exact payoffs
    def _rho(self, tables, seqs: np.ndarray, device) -> torch.Tensor:
        """Product of the table entries along each row of `seqs`: [n, len(seqs)]."""
        T = torch.as_tensor(tables, dtype=torch.float64, device=device).reshape(len(tables), -1)
        T = torch.cat([T, torch.ones(len(T), 1, dtype=torch.float64, device=device)], 1)
        idx = torch.as_tensor(seqs.reshape(-1), device=device)
        return T[:, idx].view(len(T), seqs.shape[0], seqs.shape[1]).prod(-1)

    def realization(self, tables, seat: int, device="cpu", chunk: int = 512) -> torch.Tensor:
        """Realization weight of each terminal's sequence for the player in `seat`: [n, n_terminals]."""
        seqs = self.term_seq0 if seat == 0 else self.term_seq1
        return torch.cat([self._rho(tables[a : a + chunk], seqs, device) for a in range(0, len(tables), chunk)])

    def payoff_matrix(self, tables0, tables1, device="cpu") -> np.ndarray:
        """V[i, j], the expected return to seat 0 of tables0[i] in seat 0 against tables1[j] in seat 1."""
        w = torch.as_tensor(self.term_weight, dtype=torch.float64, device=device)
        u0 = self.realization(tables0, 0, device)
        u1 = self.realization(tables1, 1, device)
        return ((u0 * w) @ u1.T).cpu().numpy()

    def margins(self, tables, opponents, device="cpu") -> np.ndarray:
        """Seat-averaged margin of each table over each opponent: [len(tables), len(opponents)]."""
        a = self.payoff_matrix(tables, opponents, device)
        b = self.payoff_matrix(opponents, tables, device)
        return 0.5 * (a - b.T)

    def node_reach(self, tables, opponents, seat: int, device="cpu") -> np.ndarray:
        """Reach probability of every decision node with tables[i] in `seat` against opponents[i]."""
        mine, theirs = (self.node_seq0, self.node_seq1) if seat == 0 else (self.node_seq1, self.node_seq0)
        w = torch.as_tensor(self.node_chance, dtype=torch.float64, device=device)
        return (self._rho(tables, mine, device) * self._rho(opponents, theirs, device) * w).cpu().numpy()

    def state_reach(self, tables, opponent, device="cpu", out: np.ndarray | None = None) -> np.ndarray:
        """Reach mass of every information state, summed over both seats, for each table against one
        opponent: [len(tables), S]. Adds into `out` when given."""
        out = np.zeros((len(tables), self.S)) if out is None else out
        opponents = np.repeat(np.asarray(opponent)[None], len(tables), 0)
        for seat in (0, 1):
            r = self.node_reach(tables, opponents, seat, device)
            keep = self.node_player == seat
            np.add.at(out.T, self.node_info[keep], r[:, keep].T)
        return out

    # sampling
    def sample_hand(self, table, opponent, seat: int, u: Sequence[float], ui: int):
        """One hand with `table` in `seat`. Tables are nested lists [S][A], and u is a buffer of uniforms
        read from position ui. Returns the own steps [(info, action)], the own return and the next ui."""
        kind, player, info, actions, cum_prob, children = (
            self.kind, self.player, self.info, self.actions, self.cum_prob, self.children
        )  # fmt: skip
        nd, steps = 0, []
        while True:
            k = kind[nd]
            if k == TERMINAL:
                return steps, self.return0[nd] if seat == 0 else -self.return0[nd], ui
            r = u[ui]
            ui += 1
            acts = actions[nd]
            if k == CHANCE:
                cum, i = cum_prob[nd], 0
                while cum[i] < r:
                    i += 1
            else:
                pl, s = player[nd], info[nd]
                row = table[s] if pl == seat else opponent[s]
                acc, i = 0.0, 0
                for j, a in enumerate(acts):
                    acc += row[a]
                    i = j
                    if r <= acc:
                        break
                if pl == seat:
                    steps.append((s, acts[i]))
            nd = children[nd][i]

    def sample_record(self, table, opponents, n_hands: int, rng: np.random.Generator, mode: str = "probe"):
        """Hands of one strategy, from seat j % 2 in hand j. Mode "probe": hand j against opponent
        (j // 2) % len(opponents), a fixed round robin over the probe panel. Mode "pool": against a
        uniformly drawn opponent. Returns [(opponent or -1, seat, steps, return)]."""
        u = rng.random(n_hands * 32)
        out, ui = [], 0
        for j in range(n_hands):
            p = (j // 2) % len(opponents) if mode == "probe" else int(rng.integers(len(opponents)))
            seat = j % 2
            steps, ret, ui = self.sample_hand(table, opponents[p], seat, u, ui)
            if ui + 32 > len(u):
                u = np.concatenate([u, rng.random(n_hands * 32)])
            out.append((p if mode == "probe" else -1, seat, steps, ret))
        return out

    def sample_states(self, table, opponents, n_hands: int, rng: np.random.Generator) -> list[int]:
        """Information states the strategy reaches in hands against uniformly drawn opponents."""
        u = rng.random(n_hands * 32)
        ui, out = 0, []
        for j in range(n_hands):
            opp = opponents[rng.integers(len(opponents))]
            steps, _, ui = self.sample_hand(table, opp, j % 2, u, ui)
            if ui + 32 > len(u):
                u = np.concatenate([u, rng.random(n_hands * 32)])
            out += [s for s, _ in steps]
        return out

    # OpenSpiel
    def as_policy(self, table) -> ospolicy.TabularPolicy:
        t = ospolicy.TabularPolicy(self.game)
        t.action_probability_array = np.asarray(table, dtype=np.float64)
        return t

    def openspiel_payoff(self, table0, table1) -> float:
        policies = [self.as_policy(table0), self.as_policy(table1)]
        return float(expected_game_score.policy_value(self.game.new_initial_state(), policies)[0])

    def exploitability(self, table) -> float:
        return float(exploitability.exploitability(self.game, self.as_policy(table)))

    def best_response_table(self, opponent) -> np.ndarray:
        """Exact best response to `opponent` in both seats; uniform where the best response never arrives."""
        out = np.zeros((self.S, self.A))
        for s in range(self.S):
            out[s, self.legal[s]] = 1.0 / len(self.legal[s])
        opp = self.as_policy(opponent)
        for pl in (0, 1):
            action = best_response.BestResponsePolicy(self.game, pl, opp).best_response_action
            for s in np.nonzero(self.owner == pl)[0]:
                try:
                    a = action(self._state_strings[int(s)])
                except Exception:  # OpenSpiel raises for states the best response never reaches
                    continue
                out[s] = 0.0
                out[s, a] = 1.0
        return out

    def verify_sequence_form(self, tables, n_pairs: int = 8, seed: int = 0) -> float:
        """Largest |sequence form - expected_game_score| over random ordered pairs of `tables`."""
        rng = np.random.default_rng(seed)
        V = self.payoff_matrix(tables, tables)
        worst = 0.0
        for _ in range(n_pairs):
            i, j = int(rng.integers(len(tables))), int(rng.integers(len(tables)))
            worst = max(worst, abs(self.openspiel_payoff(tables[i], tables[j]) - V[i, j]))
        return worst


class SequenceFormBR:
    """Exact best-response values and exploitability for a batch of tables through the sequence form.

    The opponent's realization weights give every terminal a counterfactual weight, which is added to the
    best responder's last sequence and backed up through its information states, deepest first: max over
    the legal actions, then added to the parent sequence.
    """

    def __init__(self, tree: LeducTree):
        self.tree = tree
        S, pad = tree.S, tree.pad
        self.last, self.parent, self.levels = {}, {}, {}
        for p in (0, 1):
            seqs = tree.term_seq0 if p == 0 else tree.term_seq1
            cnt = (seqs != pad).sum(1)
            self.last[p] = np.where(cnt > 0, seqs[np.arange(len(seqs)), np.maximum(cnt - 1, 0)], pad)
            node_seqs = tree.node_seq0 if p == 0 else tree.node_seq1
            parent = np.full(S, -1, np.int64)
            for node in np.nonzero(tree.node_player == p)[0]:
                row = node_seqs[node]
                c = int((row != pad).sum())
                q = int(row[c - 1]) if c else pad
                s = int(tree.node_info[node])
                assert parent[s] in (-1, q), "perfect recall violated"
                parent[s] = q
            own = np.nonzero(tree.owner == p)[0]
            assert (parent[own] >= 0).all()
            self.parent[p] = parent
            self.levels[p] = [own[tree.prefix_len[own] == d] for d in range(tree.L, 0, -1)]

    def br_values(self, tables, p: int, chunk: int = 1024) -> np.ndarray:
        """Value to player p of its best response against each table's other seat: [n]."""
        tree = self.tree
        S, A, pad = tree.S, tree.A, tree.pad
        w_term = torch.as_tensor(tree.term_weight * (1.0 if p == 0 else -1.0), dtype=torch.float64)
        last = torch.as_tensor(self.last[p])
        M = torch.as_tensor(tree.mask)
        out = []
        for a in range(0, len(tables), chunk):
            T = tables[a : a + chunk]
            w = tree.realization(T, 1 - p) * w_term
            Q = torch.zeros(len(T), S * A + 1, dtype=torch.float64)
            Q.index_add_(1, last, w)
            for states in self.levels[p]:
                idx = torch.as_tensor(states)
                q = Q[:, : S * A].reshape(len(T), S, A)[:, idx].masked_fill(~M[idx][None], -np.inf)
                Q.index_add_(1, torch.as_tensor(self.parent[p][states]), q.max(-1).values)
            out.append(Q[:, pad])
        return torch.cat(out).numpy()

    def exploitability(self, tables) -> np.ndarray:
        tables = np.asarray(tables, dtype=np.float64)
        return 0.5 * (self.br_values(tables, 0) + self.br_values(tables, 1))


def check_valid(tree: LeducTree, tables, tol: float = 1e-9) -> dict:
    """Rows sum to one over the legal actions and put no mass on illegal ones."""
    t = np.asarray(tables)
    illegal = float(np.abs(t * (~tree.mask)[None]).max())
    row_error = float(np.abs((t * tree.mask[None]).sum(-1) - 1).max())
    return dict(max_illegal_mass=illegal, max_row_sum_error=row_error, ok=illegal <= tol and row_error <= 1e-6)


# OpenSpiel's exploitability and best response take 0.2 s per table, so batches go to a pool of forked
# workers, each holding its own tree. "fork" rather than "spawn", which would re-run the calling script.
_worker_tree: LeducTree | None = None


def _init_worker(game_name: str) -> None:
    global _worker_tree
    _worker_tree = LeducTree(game_name)


def _exploitability(table) -> float:
    return _worker_tree.exploitability(table)


def _best_response(table) -> np.ndarray:
    return _worker_tree.best_response_table(table)


def _map_tables(fn, local, tables, workers: int, chunksize: int):
    if workers <= 1 or len(tables) < 2 * workers:
        return [local(t) for t in tables]
    with mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(GAME,)) as pool:
        return pool.map(fn, list(tables), chunksize=chunksize)


def exploitabilities(tables, workers: int = 8, tree: LeducTree | None = None) -> np.ndarray:
    """Exact exploitability of each table through OpenSpiel."""
    small = workers <= 1 or len(tables) < 2 * workers
    local = (tree or LeducTree()).exploitability if small else None
    return np.array(_map_tables(_exploitability, local, tables, workers, chunksize=4))


def best_response_tables(tables, workers: int = 8, tree: LeducTree | None = None) -> np.ndarray:
    """Exact two-seat best response to each table."""
    small = workers <= 1 or len(tables) < 2 * workers
    local = (tree or LeducTree()).best_response_table if small else None
    return np.stack(_map_tables(_best_response, local, tables, workers, chunksize=2))
