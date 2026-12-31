"""Opponents written against an inferred policy in the iterated prisoner's dilemma.

The candidates are deterministic memory-one and memory-two tables. A table has one entry per situation:
entry 0 is the first move; 1 + j is the move after the joint move j = 2 * own + opponent at t-1 (CC, CD,
DC, DD); with memory two, 5 + 4 j(t-2) + j(t-1) from turn 2 on. An entry of 1 defects.

Against a deterministic (greedy) policy every table is enumerated exactly as a game tree that branches
only where an entry is used for the first time.
"""

from __future__ import annotations

import torch
from torch import Tensor

from playread.games.ipd import TURNS, mean_scores, play
from playread.models.ipd import IPDReader, IPDReaderPlayer, Memory


def table_entries(n_memory: int) -> int:
    return 5 if n_memory == 1 else 21


def entry_index(t: int, me: Tensor, op: Tensor, n_memory: int) -> Tensor:
    """Entry of each match's table used at turn t."""
    B = me.shape[0]
    if t == 0:
        return torch.zeros(B, dtype=torch.long, device=me.device)
    j1 = (2 * me[:, t - 1] + op[:, t - 1]).long()
    if n_memory == 1 or t == 1:
        return 1 + j1
    return 5 + 4 * (2 * me[:, t - 2] + op[:, t - 2]).long() + j1


class TablePlayer:
    """Deterministic memory-n tables [n, entries], one per match."""

    def __init__(self, tables: Tensor, n_memory: int):
        self.tables, self.n_memory = tables.float(), n_memory

    def reset(self, n: int, device) -> None:
        self.tables = self.tables.to(device)
        self.ar = torch.arange(n, device=device)

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        return self.tables[self.ar, entry_index(t, me, op, self.n_memory)]

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        pass


@torch.no_grad()
def enumerate_exploiters(
    net: IPDReader, memory: Memory, n_memory: int, cap: int, max_leaves: int, device: torch.device | str = "cpu"
) -> tuple[Tensor, Tensor, Tensor, bool]:
    """Every deterministic memory-n table against the greedy policy of one read strategy.

    Returns tables [L, entries] (-1 where an entry is never used), the table's and the policy's scores
    per turn [L], and whether `max_leaves` cut the enumeration short. At most `cap` matches run at once.
    """
    E = table_entries(n_memory)
    stack = [
        dict(
            t=0,
            tab=torch.full((1, E), -1, dtype=torch.long, device=device),
            X=torch.zeros(1, TURNS, device=device),
            Y=torch.zeros(1, TURNS, device=device),
            cache=None,
        )
    ]
    tabs, xs, ys = [], [], []
    n_leaves, truncated = 0, False
    while stack:
        st = stack.pop()
        tab, X, Y = st["tab"], st["X"], st["Y"]
        R = tab.shape[0]
        pl = IPDReaderPlayer(net, memory, R, greedy=True)
        pl.reset(R, device)
        if st["cache"] is not None:
            pl.cache = st["cache"]
        for t in range(st["t"], TURNS):
            a = pl.p_defect(t, Y, X)  # the policy moves at the same time
            e = entry_index(t, X, Y, n_memory)
            ar = torch.arange(R, device=device)
            v = tab[ar, e]
            unset = v < 0
            dup = unset.nonzero()[:, 0]
            idx = torch.cat([ar, dup])
            newv = torch.cat([torch.where(unset, torch.zeros_like(v), v), torch.ones_like(dup)])
            tab = tab[idx]
            R = len(idx)
            tab[torch.arange(R, device=device), e[idx]] = newv
            if len(dup):
                X, Y, a = X[idx], Y[idx], a[idx]
                pl.select(idx)
            X[:, t] = newv.float()
            Y[:, t] = a
            if cap < R:
                tail = torch.arange(cap, R, device=device)
                stack.append(
                    dict(
                        t=t + 1, tab=tab[tail], X=X[tail], Y=Y[tail], cache=[(k[tail], vv[tail]) for k, vv in pl.cache]
                    )
                )
                keep = torch.arange(cap, device=device)
                tab, X, Y = tab[keep], X[keep], Y[keep]
                pl.select(keep)
                R = cap
        sx, sy = mean_scores(X, Y)
        tabs.append(tab.cpu())
        xs.append(sx.cpu())
        ys.append(sy.cpu())
        n_leaves += R
        if n_leaves > max_leaves:
            truncated = bool(stack)
            break
    return torch.cat(tabs), torch.cat(xs), torch.cat(ys), truncated


@torch.no_grad()
def exploit_margins(
    tables: Tensor,
    n_memory: int,
    net: IPDReader,
    memory: Memory,
    greedy: bool,
    samples: int,
    seed: int = 77,
    chunk: int = 512,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Full tables [K, entries] against one read strategy's policy -> mean margin (table minus policy) and
    the table's score per turn [K]."""
    reps = 1 if greedy else samples
    margin, score = torch.zeros(len(tables)), torch.zeros(len(tables))
    for s in range(reps):
        g = torch.Generator(device=device).manual_seed(seed + s)
        for a in range(0, len(tables), chunk):
            tb = tables[a : a + chunk]
            A, B = play(
                TablePlayer(tb, n_memory),
                IPDReaderPlayer(net, memory, len(tb), greedy),
                len(tb),
                device=device,
                generator=g,
            )
            x, y = mean_scores(A.cpu(), B.cpu())
            margin[a : a + len(tb)] += (x - y) / reps
            score[a : a + len(tb)] += x / reps
    return margin, score


def table_text(tab: Tensor, n_memory: int) -> str:
    """A table in words; joint moves are (table, policy) and '-' marks an unused entry."""
    j, s = ["CC", "CD", "DC", "DD"], "CD"

    def move(e):
        return "-" if tab[e] < 0 else s[int(tab[e])]

    first = f"first:{s[max(0, int(tab[0]))]}"
    if n_memory == 1:
        return "  ".join([first] + [f"after {j[i]}:{move(1 + i)}" for i in range(4)])
    turn2 = "turn 2 " + ",".join(f"{j[i]}>{move(1 + i)}" for i in range(4))
    then = "then " + ",".join(f"{j[a]}{j[b]}>{move(5 + 4 * a + b)}" for a in range(4) for b in range(4))
    return "  ".join([first, turn2, then])
