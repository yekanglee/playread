"""Interactive imitation (DAgger, Ross et al. 2011).

During training a reader drives matches against training opponents with a per-step mixture of its own
action and the true strategy's action, and is trained on the true strategy's action in every state
reached. The share of the true strategy falls linearly from 1 to 0 over the first part of training.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from playread.games.hill import HillPolicy, make_env, sample_rules
from playread.strategies.hill import ScriptedPolicy


@dataclass
class InteractiveImitation:
    """Settings of the interactive-imitation matches.

    Args:
        params: strategy parameters of every row of the records.
        opponents: rows the opponents of these matches are drawn from.
        conditions: conditions the matches are played under, one drawn per batch.
        copies: matches per strategy and batch.
        beta_fraction: share of training over which the true strategy's share falls from 1 to 0.
        max_force: force bound of the game, applied to the labels.
        random_rules: play every batch's matches under rules drawn from games.hill.RULE_RANGES.
    """

    params: Sequence[dict]
    opponents: Sequence[int]
    conditions: Sequence[int]
    copies: int = 4
    beta_fraction: float = 0.5
    max_force: float = 1.0
    random_rules: bool = False

    def beta(self, epoch: int, epochs: int) -> float:
        """Share of the true strategy at `epoch`."""
        return max(0.0, 1.0 - epoch / max(1.0, self.beta_fraction * epochs))

    def draw_condition(self, generator: torch.Generator) -> int:
        return self.conditions[int(torch.randint(len(self.conditions), (1,), generator=generator))]


class MixturePolicy:
    """Drives a match with a per-step mixture of the reader and the true strategy and records the true
    strategy's action in every state reached."""

    def __init__(self, player, true_policy: ScriptedPolicy, beta: float, max_force: float):
        self.player, self.true_policy, self.beta, self.max_force = player, true_policy, beta, max_force

    def reset(self, batch_size: int, device) -> None:
        self.player.reset(batch_size, device)
        self.true_policy.reset(batch_size, device)
        self.seat = None
        self.states, self.labels, self.own, self.opp = [], [], [], []

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        self.seat = seat
        a_reader = self.player(s, seat)
        a_true = self.true_policy(s, seat)
        self.states.append(s)
        self.labels.append(a_true.clamp(-self.max_force, self.max_force))
        use_true = torch.rand(s.shape[0], 1, device=s.device) < self.beta
        return torch.where(use_true, a_true, a_reader)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        self.player.observe(action_a, action_b, pos_a, pos_b)
        self.true_policy.observe(action_a, action_b, pos_a, pos_b)
        if self.seat is None:
            return
        self.own.append(action_a if self.seat == 0 else action_b)
        self.opp.append(action_b if self.seat == 0 else action_a)


def mixture_rollout(
    player: HillPolicy,
    cfg: InteractiveImitation,
    sel: Tensor,
    beta: float,
    generator: torch.Generator,
    condition: int,
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Play cfg.copies matches per strategy in `sel` under the mixture, against random opponents.

    `player` plays len(sel) * cfg.copies matches, row b playing strategy sel[b % len(sel)].
    Returns states, own actions, opponent actions and labels (the true strategy's actions), each
    [len(sel), copies, T, ...].
    """
    n, copies = len(sel), cfg.copies
    batch = n * copies
    opp_rows = torch.tensor(cfg.opponents)[torch.randint(len(cfg.opponents), (batch,), generator=generator)]
    rules = sample_rules(generator) if cfg.random_rules else None
    max_force = cfg.max_force if rules is None else rules.max_force
    driver = MixturePolicy(player, ScriptedPolicy([cfg.params[int(r)] for r in sel] * copies, device), beta, max_force)
    opponent = ScriptedPolicy([cfg.params[int(r)] for r in opp_rows], device)
    make_env(condition, rules, device=device).match(driver, opponent, batch, hard=True)

    def stack(x: list[Tensor]) -> Tensor:  # steps of [copies * n, F] -> [n, copies, T, F]
        return torch.stack(x, 1).view(copies, n, -1, x[0].shape[-1]).transpose(0, 1)

    return stack(driver.states), stack(driver.own), stack(driver.opp), stack(driver.labels)
