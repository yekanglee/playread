"""Payoff tables from play."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from playread.games.hill import HillPolicy, HillRules, make_env
from playread.strategies.hill import ScriptedPolicy


def payoff_table(
    make_player: Callable[[], HillPolicy],
    n_strategies: int,
    opponents: Sequence[dict],
    condition: int,
    n_starts: int,
    *,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> Tensor:
    """Mean margin of each of n strategies against each opponent [n, len(opponents)].

    `make_player()` returns a batched player of n_strategies * n_starts matches, row b playing strategy
    b % n_strategies. Opponents are scripted parameter dicts. Starts are drawn from a generator seeded
    with `seed` (default 1000 + condition), shared by all opponents in turn.
    """
    env = make_env(condition, rules, observe_rules=observe_rules, device=device)
    generator = torch.Generator(device=device).manual_seed(1000 + condition if seed is None else seed)
    batch = n_strategies * n_starts
    out = torch.zeros(n_strategies, len(opponents))
    for j, params in enumerate(opponents):
        with torch.no_grad():
            margin = env.match(
                make_player(), ScriptedPolicy([params] * batch, device), batch, hard=True, generator=generator
            )
        out[:, j] = margin.view(n_starts, n_strategies).mean(0).cpu()
    return out


def payoff_rows(
    players: Sequence[HillPolicy],
    opponents: Sequence[dict],
    condition: int,
    n_starts: int,
    *,
    rules: HillRules | None = None,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> Tensor:
    """Mean margin of each player against each opponent [len(players), len(opponents)], one batch per
    player holding every opponent n_starts times. Starts come from a generator seeded with `seed`
    (default 2000 + condition), shared by all players in turn."""
    env = make_env(condition, rules, observe_rules=observe_rules, device=device)
    generator = torch.Generator(device=device).manual_seed(2000 + condition if seed is None else seed)
    repeated = [q for q in opponents for _ in range(n_starts)]
    out = torch.zeros(len(players), len(opponents))
    for i, player in enumerate(players):
        with torch.no_grad():
            margin = env.match(player, ScriptedPolicy(repeated, device), len(repeated), hard=True, generator=generator)
        out[i] = margin.view(len(opponents), n_starts).mean(1).cpu()
    return out
