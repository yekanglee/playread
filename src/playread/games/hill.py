"""King of the hill.

Two agents move in a square arena by applying bounded forces. At every step the agent closer to the hill
at the origin scores a point, and the margin of a match is the mean score difference over the episode.
The physics follows the multi-particle environment: velocity damping, soft contact between the agents
and soft walls.

A condition fixes the damping and a constant wind along x for a whole match. The game is written in
torch, so thousands of matches run as one batch and an episode is differentiable end to end.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Protocol

import torch
from torch import Tensor

STATE_FEATURES = (
    "my_x", "my_y", "my_vx", "my_vy",
    "opp_x", "opp_y", "opp_vx", "opp_vy",
    "hill_dx", "hill_dy", "opp_hill_dist", "my_hill_dist",
    "t_frac", "damping", "wind",
)  # fmt: skip
RULE_FEATURES = (
    "log_contact_k", "log_contact_dist", "log_contact_margin",
    "log_wall", "log_max_force", "log_max_speed", "log_dt",
)  # fmt: skip
ACTION_DIM = 2

CONDITIONS = tuple((damping, wind) for damping in (0.15, 0.25, 0.40) for wind in (-0.10, 0.0, 0.10))
STANDARD_CONDITION = CONDITIONS.index((0.25, 0.0))
HELDOUT_CONDITIONS = tuple(CONDITIONS.index(c) for c in ((0.40, 0.10), (0.15, -0.10), (0.40, -0.10)))
TRAIN_CONDITIONS = tuple(k for k in range(len(CONDITIONS)) if k not in HELDOUT_CONDITIONS)


@dataclass(frozen=True)
class HillRules:
    """Physics parameters of the simulator. The defaults are the published game."""

    contact_k: float = 0.25
    contact_dist: float = 0.15
    contact_margin: float = 0.02
    wall: float = 1.0
    max_force: float = 1.0
    max_speed: float = 1.0
    dt: float = 0.1

    def log_ratios(self) -> list[float]:
        """Log of each parameter relative to the published value, in RULE_FEATURES order."""
        published = asdict(HillRules())
        return [math.log(value / published[name]) for name, value in asdict(self).items()]


# Ranges of the rule distribution used to train readers that act under changed physics. Each range
# excludes the changed-rule test setting of its parameter (HELDOUT_RULES), on the far side of the
# published value.
RULE_RANGES = {
    "contact_k": (0.10, 0.50),
    "contact_dist": (0.08, 0.22),
    "contact_margin": (0.012, 0.040),
    "wall": (0.75, 1.40),
    "max_force": (0.70, 1.60),
    "max_speed": (0.45, 1.60),
    "dt": (0.060, 0.125),
}
HELDOUT_RULES = {
    "contact_k": 0.75,
    "contact_dist": 0.30,
    "contact_margin": 0.06,
    "wall": 0.60,
    "max_force": 0.50,
    "max_speed": 0.30,
    "dt": 0.15,
}
# The changes of physics that readers are tested under, one parameter each and outside RULE_RANGES.
CHANGED_RULES = {
    "standard": HillRules(),
    "speed": HillRules(max_speed=0.3),
    "force": HillRules(max_force=0.5),
    "step": HillRules(dt=0.15),
}


def sample_rules(generator: torch.Generator | None = None) -> HillRules:
    """Draw every parameter log-uniformly from RULE_RANGES."""
    u = torch.rand(len(RULE_RANGES), generator=generator)
    values = {
        name: float(math.exp(math.log(lo) + float(x) * (math.log(hi) - math.log(lo))))
        for x, (name, (lo, hi)) in zip(u, RULE_RANGES.items())
    }
    return HillRules(**values)


class HillPolicy(Protocol):
    """A batch of agents. `seat` is 0 for the first player of the match and 1 for the second."""

    def reset(self, batch_size: int, device: torch.device | str) -> None: ...

    def __call__(self, state: Tensor, seat: int) -> Tensor: ...

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None: ...


class Hill:
    """The game under one condition and one set of rules.

    Args:
        damping: velocity damping per step.
        wind: constant force along x.
        rules: physics parameters, the published ones by default.
        horizon: steps per match.
        tau: temperature of the smooth step score used when `hard=False`.
        observe_rules: append the rule log-ratios to every state, so a policy can condition on them.
        device: torch device of the simulation.
    """

    def __init__(
        self,
        damping: float = 0.25,
        wind: float = 0.0,
        rules: HillRules | None = None,
        *,
        horizon: int = 100,
        tau: float = 0.05,
        observe_rules: bool = False,
        device: torch.device | str = "cpu",
    ):
        self.rules = rules or HillRules()
        self.damping, self.wind = float(damping), float(wind)
        self.horizon, self.tau = horizon, tau
        self.observe_rules = observe_rules
        self.device = device
        self._rule_vec = (
            torch.tensor(self.rules.log_ratios(), dtype=torch.float32, device=device) if observe_rules else None
        )

    @property
    def state_dim(self) -> int:
        return len(STATE_FEATURES) + (len(RULE_FEATURES) if self.observe_rules else 0)

    def _contact_force(self, pa: Tensor, pb: Tensor) -> Tensor:
        """Soft repulsion on a from b."""
        r = self.rules
        d = pa - pb
        dist = d.norm(dim=1, keepdim=True).clamp(min=1e-6)
        penetration = torch.nn.functional.softplus(-(dist - r.contact_dist) / r.contact_margin) * r.contact_margin
        return r.contact_k * penetration / dist * d

    def _wall_force(self, p: Tensor) -> Tensor:
        over = (p.abs() - self.rules.wall).clamp(min=0.0)
        return -torch.sign(p) * over * 10.0

    def _observation(self, pos: list[Tensor], vel: list[Tensor], me: int, t: int, ones: Tensor) -> Tensor:
        op = 1 - me
        state = torch.cat(
            [
                pos[me], vel[me], pos[op], vel[op], -pos[me],
                pos[op].norm(dim=1, keepdim=True), pos[me].norm(dim=1, keepdim=True),
                (ones * t / self.horizon)[:, None], (ones * self.damping)[:, None], (ones * self.wind)[:, None],
            ],
            dim=1,
        )  # fmt: skip
        if self._rule_vec is not None:
            state = torch.cat([state, self._rule_vec.expand(len(ones), -1)], dim=1)
        return state

    def match(
        self,
        policy_a: HillPolicy,
        policy_b: HillPolicy,
        batch_size: int = 1,
        *,
        hard: bool = True,
        generator: torch.Generator | None = None,
        record: bool = False,
        init: tuple[Tensor, Tensor] | None = None,
        detach_record: bool = True,
        n_steps: int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, list[Tensor]]]:
        """Play `batch_size` matches of a against b from random starts.

        Returns the margin of a over b, shape [batch_size] in [-1, 1]. With `record=True` also returns
        the states and actions of both seats: {"state": [S_a, S_b], "action": [A_a, A_b]} with
        S [batch, steps, state_dim] and A [batch, steps, 2].
        """
        dev, rules, B = self.device, self.rules, batch_size
        if init is None:
            angle = torch.rand(B, device=dev, generator=generator) * 6.2832
            radius = 0.6 + 0.3 * torch.rand(B, device=dev, generator=generator)
            pos_a = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], 1)
            pos_b = -pos_a + 0.05 * torch.randn(B, 2, device=dev, generator=generator)
        else:
            pos_a, pos_b = init
        vel_a = torch.zeros(B, 2, device=dev)
        vel_b = torch.zeros(B, 2, device=dev)
        policies = (policy_a, policy_b)
        for policy in policies:
            policy.reset(B, dev)
        ones = torch.ones(B, device=dev)
        wind = torch.tensor([self.wind, 0.0], device=dev)
        score = torch.zeros(B, device=dev)
        trace = {"state": [[], []], "action": [[], []]} if record else None

        for t in range(self.horizon if n_steps is None else n_steps):
            pos, vel = [pos_a, pos_b], [vel_a, vel_b]
            actions = []
            for seat in range(2):
                state = self._observation(pos, vel, seat, t, ones)
                action = policies[seat](state, seat).clamp(-rules.max_force, rules.max_force)
                actions.append(action)
                if record:
                    trace["state"][seat].append(state.detach() if detach_record else state)
                    trace["action"][seat].append(action.detach() if detach_record else action)
            for policy in policies:
                policy.observe(actions[0].detach(), actions[1].detach(), pos_a.detach(), pos_b.detach())

            force_a = actions[0] + self._contact_force(pos_a, pos_b) + self._wall_force(pos_a) + wind
            force_b = actions[1] + self._contact_force(pos_b, pos_a) + self._wall_force(pos_b) + wind
            vel_a = _clip_speed(vel_a * (1.0 - self.damping) + force_a * rules.dt, rules.max_speed)
            vel_b = _clip_speed(vel_b * (1.0 - self.damping) + force_b * rules.dt, rules.max_speed)
            pos_a = pos_a + vel_a * rules.dt
            pos_b = pos_b + vel_b * rules.dt

            gap = pos_b.norm(dim=1) - pos_a.norm(dim=1)  # positive when a is closer to the hill
            step = (gap > 0).float() if hard else torch.sigmoid(gap / self.tau)
            score = score + (2.0 * step - 1.0)

        margin = score / self.horizon
        if not record:
            return margin
        trace["state"] = [torch.stack(x, 1) for x in trace["state"]]
        trace["action"] = [torch.stack(x, 1) for x in trace["action"]]
        return margin, trace


def _clip_speed(v: Tensor, max_speed: float) -> Tensor:
    speed = v.norm(dim=1, keepdim=True).clamp(min=1e-6)
    return v * (speed.clamp(max=max_speed) / speed)


def make_env(
    condition: int,
    rules: HillRules | None = None,
    *,
    observe_rules: bool = False,
    device: torch.device | str = "cpu",
) -> Hill:
    """The game under condition `condition` of CONDITIONS."""
    damping, wind = CONDITIONS[condition]
    return Hill(damping, wind, rules, observe_rules=observe_rules, device=device)
