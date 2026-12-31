"""Scoring inferred policies in the iterated prisoner's dilemma.

An inferred policy plays the real library strategies, and its per-opponent scores are ranked against
the true ones. Scores tie often in this game (deterministic pairs repeat the same match), so the rank
correlation averages tied ranks.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor

from playread.games.ipd import IPDPlayer, LibraryPlayer, Rule, play


def spearman(pred, true) -> float:
    """Spearman correlation with tied ranks averaged; NaN with fewer than four finite pairs or no spread."""
    a, b = np.asarray(pred, float), np.asarray(true, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4 or a[m].std() < 1e-12 or b[m].std() < 1e-12:
        return np.nan
    return np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]


def clone_scores(
    make_player: Callable[[slice, bool, int], IPDPlayer],
    opponents: Tensor,
    *,
    samples: int,
    greedy: bool,
    seed: int,
    chunk: int,
    device: torch.device | str = "cpu",
    rule: Rule | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inferred policies against library opponents [n, m] -> mean scores per turn of both sides [n, m].

    make_player(rows, greedy, seed) builds the player of strategies `rows` for rows.stop - rows.start
    times m matches. Sampled play averages `samples` plays; greedy play is one.
    """
    rule = rule or Rule()
    n, m = opponents.shape
    reps = 1 if greedy else samples
    mine, theirs = torch.zeros(n, m), torch.zeros(n, m)
    for s in range(reps):
        g = torch.Generator(device=device).manual_seed(seed + 1000 * s)
        for a in range(0, n, chunk):
            b = min(n, a + chunk) - a
            player = make_player(slice(a, a + b), greedy, seed + 31 * a)
            seeds = (torch.arange(b * m) * 7919 + seed * 104729 + s * 15485863 + a) % (2**31 - 1)
            library = LibraryPlayer(opponents[a : a + b].reshape(-1), seeds, **rule.library_kwargs())
            A, B = play(player, library, b * m, turns=rule.turns, device=device, generator=g, noise=rule.noise)
            x, y = rule.scores(A.cpu(), B.cpu(), seed=11 + seed + 1000 * s + a)
            mine[a : a + b] += x.view(b, m) / reps
            theirs[a : a + b] += y.view(b, m) / reps
    return mine.numpy(), theirs.numpy()
