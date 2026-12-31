"""The iterated prisoner's dilemma.

Moves are defect indicators (0 = cooperate, 1 = defect). The published game has 200 turns, payoffs
T=5, R=3, P=1, S=0 and no noise. Matches run as batches of torch players:

    reset(n, device)              once per batch of n matches
    p_defect(t, me, op) -> [n]    probability of defecting at turn t; me, op [n, turns] hold the moves before t
    observe(t, a_me, a_op)        both moves of turn t as played

A player whose probability is 0 or 1 is deterministic. Strategies of the Axelrod library are stepped in
Python against a puppet that carries the torch side's history, in the order of axelrod.Match.play.

Two strategies that condition only on the last joint move and on how often the opponent has defected
are also played exactly, as a Markov chain over joint states (`play_tables`).
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

TURNS = 200
PAYOFF = torch.tensor([[3.0, 0.0], [5.0, 1.0]])  # PAYOFF[own move, opponent move], 1 = defect
LIBRARY_SIZE = 221


class IPDPlayer(Protocol):
    def reset(self, n: int, device: torch.device | str) -> None: ...

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor: ...

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None: ...


@dataclass(frozen=True)
class Rule:
    """Arguments of axelrod.Match that change the game. The defaults are the published game.

    `game` is (R, S, T, P). Under `prob_end` every turn ends the match with that probability, the
    strategies are told the length is unknown (-1), and a match is scored over the turns it lasted.
    """

    turns: int = TURNS
    noise: float = 0.0
    game: tuple[float, float, float, float] | None = None
    prob_end: float | None = None

    @property
    def payoff(self) -> Tensor | None:
        if self.game is None:
            return None
        r, s, t, p = self.game
        return torch.tensor([[r, s], [t, p]])

    def library_kwargs(self) -> dict:
        return dict(turns=self.turns, noise=self.noise, game=self.game, length=-1 if self.prob_end else None)

    def lengths(self, n: int, seed: int) -> Tensor | None:
        """Played length of each match: a geometric end, capped at the number of turns."""
        if not self.prob_end:
            return None
        rng = np.random.default_rng(seed)
        return torch.tensor(np.minimum(rng.geometric(self.prob_end, size=n), self.turns), dtype=torch.long)

    def scores(self, a: Tensor, b: Tensor, seed: int) -> tuple[Tensor, Tensor]:
        return mean_scores(a, b, payoff=self.payoff, length=self.lengths(a.shape[0], seed))


def payoff_rows(a: Tensor, b: Tensor, payoff: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Moves a, b [..., T] -> payoffs per turn of a and of b."""
    a, b = a.long(), b.long()
    p = (PAYOFF if payoff is None else payoff).to(a.device)
    return p[a, b], p[b, a]


def mean_scores(
    a: Tensor, b: Tensor, payoff: Tensor | None = None, length: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Score per turn of both sides. With `length` [n], only the first length turns of a match count."""
    pa, pb = payoff_rows(a, b, payoff)
    if length is None:
        return pa.float().mean(-1), pb.float().mean(-1)
    m = (torch.arange(a.shape[-1], device=a.device) < length.to(a.device).unsqueeze(-1)).float()
    n = m.sum(-1).clamp(min=1)
    return (pa.float() * m).sum(-1) / n, (pb.float() * m).sum(-1) / n


def play(
    pa: IPDPlayer,
    pb: IPDPlayer,
    n: int,
    turns: int = TURNS,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    noise: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """n parallel matches -> moves of both sides [n, turns] (int8).

    With `noise`, each chosen move is flipped with that probability and both sides see the flipped
    move, as in axelrod.Match. Without noise no extra number is drawn.
    """
    ha = torch.zeros(n, turns, device=device)
    hb = torch.zeros(n, turns, device=device)
    pa.reset(n, device)
    pb.reset(n, device)
    for t in range(turns):
        qa = pa.p_defect(t, ha, hb)
        qb = pb.p_defect(t, hb, ha)
        a = (torch.rand(n, device=device, generator=generator) < qa).float()
        b = (torch.rand(n, device=device, generator=generator) < qb).float()
        if noise:
            a = torch.where(torch.rand(n, device=device, generator=generator) < noise, 1.0 - a, a)
            b = torch.where(torch.rand(n, device=device, generator=generator) < noise, 1.0 - b, b)
        ha[:, t] = a
        hb[:, t] = b
        pa.observe(t, a, b)
        pb.observe(t, b, a)
    return ha.to(torch.int8), hb.to(torch.int8)


# Axelrod library ---------------------------------------------------------------------------------


@functools.cache
def library_pool() -> list[type]:
    """The 221 library strategies of the published round robin, in the order of its records."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import axelrod as axl
    return [s for s in axl.strategies if not s.classifier.get("long_run_time", False)][:LIBRARY_SIZE]


def library_names() -> list[str]:
    return [s.name for s in library_pool()]


@functools.cache
def _puppet_class() -> type:
    import axelrod as axl

    class Puppet(axl.Player):
        """Carries the torch side's history for a library strategy to read. Never chooses."""

        name = "Puppet"
        classifier = {
            "memory_depth": float("inf"),
            "stochastic": False,
            "long_run_time": False,
            "inspects_source": False,
            "manipulates_source": False,
            "manipulates_state": False,
        }

        def strategy(self, opponent):
            raise RuntimeError("the puppet does not choose")

    return Puppet


class LibraryPlayer:
    """n library strategies as one batched player.

    `noise`, `game` and `length` are passed to the strategies as axelrod.Match passes them, since some
    strategies read the payoffs or the remaining turns.
    """

    def __init__(
        self,
        library_idx: Sequence[int] | Tensor,
        seeds: Sequence[int] | Tensor,
        turns: int = TURNS,
        noise: float = 0.0,
        game: tuple[float, float, float, float] | None = None,
        length: int | None = None,
    ):
        self.library_idx = [int(i) for i in library_idx]
        self.seeds = [int(s) for s in seeds]
        self.noise, self.game = float(noise), game
        self.length = turns if length is None else length

    def reset(self, n: int, device: torch.device | str) -> None:
        import axelrod as axl

        assert n == len(self.library_idx)
        pool, puppet = library_pool(), _puppet_class()
        game = axl.Game() if self.game is None else axl.Game(*self.game)
        self.device = device
        self.C, self.D = axl.Action.C, axl.Action.D
        self.strategies, self.puppets = [], []
        for i, seed in zip(self.library_idx, self.seeds):
            s, p = pool[i](), puppet()
            for x in (s, p):
                x.set_match_attributes(length=self.length, game=game, noise=self.noise)
            if axl.Classifiers["stochastic"](s):
                s.set_seed(seed)
            self.strategies.append(s)
            self.puppets.append(p)

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        moves = [s.strategy(p) for s, p in zip(self.strategies, self.puppets)]
        return torch.tensor([1.0 if x == self.D else 0.0 for x in moves], device=self.device)

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        # The executed moves, which under interactive imitation need not be the strategy's own choice.
        C, D = self.C, self.D
        for s, p, x, y in zip(self.strategies, self.puppets, a_me.tolist(), a_op.tolist()):
            x = D if x > 0.5 else C
            y = D if y > 0.5 else C
            s.update_history(x, y)
            p.update_history(y, x)


# Exact play of two count tables ------------------------------------------------------------------
# A count table conditions on the last joint move h = 2 * own + opponent (CC, CD, DC, DD) and on the
# opponent's defections so far, counted 0, 1 or 2+. The pair of tables is a Markov chain over
# (h, i's count, j's count).

DEFECTION_LEVELS = 3
_PAYOFF64 = PAYOFF.double()


def _count(u: int, a: int) -> int:
    return min(DEFECTION_LEVELS - 1, u + a)


def _build_chain() -> dict:
    K = DEFECTION_LEVELS
    S = 4 * K * K
    nxt = np.zeros((S, 2, 2), np.int64)
    for h in range(4):
        for ui in range(K):
            for uj in range(K):
                s = h * K * K + ui * K + uj
                for ai in (0, 1):
                    for aj in (0, 1):
                        nxt[s, ai, aj] = (2 * ai + aj) * K * K + _count(ui, aj) * K + _count(uj, ai)
    opening = np.zeros((2, 2), np.int64)
    for ai in (0, 1):
        for aj in (0, 1):
            opening[ai, aj] = (2 * ai + aj) * K * K + _count(0, aj) * K + _count(0, ai)
    return dict(
        S=S,
        next=torch.tensor(nxt),
        h=np.array([s // (K * K) for s in range(S)]),
        ui=np.array([(s // K) % K for s in range(S)]),
        uj=np.array([s % K for s in range(S)]),
        mirror=np.array([0, 2, 1, 3]),
        opening=opening,
    )


_CHAIN = _build_chain()


def table_chain(pc: Tensor, qc: Tensor, oi: Tensor, oj: Tensor, horizon: int = TURNS) -> tuple[Tensor, Tensor, Tensor]:
    """Cooperation probabilities pc, qc [b, S] of i and j on joint states, opening P(C) oi, oj [b] ->
    mean payoff per turn of i and of j over the horizon, and the mean state occupancy [b, S]."""
    S, nxt = _CHAIN["S"], _CHAIN["next"]
    b = pc.shape[0]
    trans = torch.zeros(b, S, S, dtype=pc.dtype)
    r = torch.zeros(b, S, dtype=pc.dtype)
    rj = torch.zeros(b, S, dtype=pc.dtype)
    for ai in (0, 1):
        pa = pc if ai == 0 else 1 - pc
        for aj in (0, 1):
            pb = qc if aj == 0 else 1 - qc
            trans = trans.scatter_add(2, nxt[:, ai, aj].expand(b, S).unsqueeze(-1), (pa * pb).unsqueeze(-1))
            r = r + pa * pb * _PAYOFF64[ai, aj]
            rj = rj + pa * pb * _PAYOFF64[aj, ai]
    d = torch.zeros(b, S, dtype=pc.dtype)
    for ai in (0, 1):
        for aj in (0, 1):
            w = (oi if ai == 0 else 1 - oi) * (oj if aj == 0 else 1 - oj)
            d[:, _CHAIN["opening"][ai, aj]] += w
    occupancy = torch.zeros(b, S, dtype=pc.dtype)
    for _ in range(horizon):
        occupancy = occupancy + d
        d = torch.bmm(d.unsqueeze(1), trans).squeeze(1)
    occupancy = occupancy / horizon
    return (occupancy * r).sum(-1), (occupancy * rj).sum(-1), occupancy


def play_tables(
    table_i: np.ndarray,
    open_i: float,
    tables_j: Sequence[np.ndarray],
    opens_j: Sequence[float],
    horizon: int = TURNS,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact play of the count table [4, 3] of i against each table of j -> payoffs per turn of i and j."""
    ch = _CHAIN
    pc = torch.tensor(np.stack([table_i[ch["h"], ch["ui"]] for _ in tables_j]), dtype=torch.float64)
    qc = torch.tensor(np.stack([t[ch["mirror"][ch["h"]], ch["uj"]] for t in tables_j]), dtype=torch.float64)
    oi = torch.full((len(tables_j),), float(open_i), dtype=torch.float64)
    oj = torch.tensor(list(opens_j), dtype=torch.float64)
    with torch.no_grad():
        mine, theirs, _ = table_chain(pc, qc, oi, oj, horizon)
    return mine.numpy(), theirs.numpy()
