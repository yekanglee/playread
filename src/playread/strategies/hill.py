"""Scripted strategies for king of the hill.

Every strategy applies one rule with its own weights:

    force = w_goal (goal - position) - w_brake velocity
            + w_ram threat ram + w_dodge near closing dodge + noise

The goal is the hill, or a point ahead on an orbit of radius orbit_r. Ramming pushes toward the
opponent's position plus `lead` times its velocity and switches on when the opponent is nearer the hill
(or, for chasers, simply within range). Dodging moves sideways when the opponent is close and closing in.

Three archetypes beat each other in a cycle: a camper holds the hill against an orbiter, a pusher knocks
a camper off, and an orbiter escapes a pusher. A population is drawn around them in four families:

    static      the rule as is
    condition   w_goal scales with the damping of the condition
    adaptive    a running estimate of the opponent's aggression switches to orbit and dodge; half of
                them also start ramming once they have been rammed
    stochastic  large action noise
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

PARAMS = (
    "w_goal", "w_brake", "w_ram", "lead", "w_dodge", "orbit_r", "orbit_w",
    "adapt", "grudge", "cond_gain", "noise", "chase",
)  # fmt: skip

ARCHETYPES = {
    "camper": dict(w_goal=1.6, w_brake=0.8, w_ram=0.0, lead=0.0, w_dodge=0.0, orbit_r=0.0, orbit_w=0.0, noise=0.02),
    "pusher": dict(w_goal=1.0, w_brake=0.3, w_ram=2.0, lead=0.6, w_dodge=0.0, orbit_r=0.0, orbit_w=0.0, noise=0.03),
    "orbiter": dict(w_goal=1.5, w_brake=0.5, w_ram=0.0, lead=0.0, w_dodge=1.0, orbit_r=0.35, orbit_w=4.0, noise=0.03),
}
for _name, _params in ARCHETYPES.items():
    _params.update(adapt=0.0, grudge=0.0, cond_gain=0.0, chase=1.0 if _name == "pusher" else 0.0)

FAMILIES = ("static", "condition", "adaptive", "stochastic")

# The probe panel: six fixed opponents that bring out different parts of a strategy.
PROBES = {
    "camper": ARCHETYPES["camper"],
    "pusher": ARCHETYPES["pusher"],
    "orbiter": ARCHETYPES["orbiter"],
    "rammer": dict(ARCHETYPES["pusher"], w_ram=3.0, lead=0.5, w_goal=0.6),
    "idler": dict(ARCHETYPES["camper"], w_goal=0.3, w_brake=1.0),
    "wanderer": dict(ARCHETYPES["orbiter"], orbit_r=0.6, orbit_w=1.0, w_dodge=0.5),
}
PROBE_NAMES = tuple(PROBES)


class ScriptedPolicy:
    """A batch of scripted strategies.

    `params` is one parameter dict, shared by every match of the batch, or a list with one dict per
    match, so that a whole population plays at once. Missing parameters default to zero.
    """

    def __init__(self, params: dict | list[dict] | tuple[dict, ...], device: torch.device | str = "cpu"):
        if isinstance(params, (list, tuple)):
            self.p = {k: torch.tensor([float(q.get(k, 0.0)) for q in params], device=device) for k in PARAMS}
        else:
            self.p = {k: float(params.get(k, 0.0)) for k in PARAMS}
        self.device = device

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        self.aggression = torch.zeros(batch_size, device=device)
        self.rammed = torch.zeros(batch_size, device=device)
        self.seat = None

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        self.seat = seat
        p = self.p
        my, v, op, ov = s[:, 0:2], s[:, 2:4], s[:, 4:6], s[:, 6:8]
        opp_d, my_d, damping = s[:, 10], s[:, 11], s[:, 13]
        B = s.shape[0]

        mode = p["adapt"] * torch.sigmoid((self.aggression - 0.4) * 10.0)
        orbit_r = p["orbit_r"] * (1.0 - mode) + 0.35 * mode
        w_dodge = p["w_dodge"] + 2.0 * mode
        w_ram = p["w_ram"] + p["grudge"] * 2.0 * self.rammed
        w_goal = p["w_goal"] * (1.0 + p["cond_gain"] * (damping - 0.25) * 4.0)

        angle = torch.atan2(my[:, 1], my[:, 0]) + p["orbit_w"] * 0.3 + 0.3 * mode
        goal = torch.stack([torch.cos(angle), torch.sin(angle)], 1) * orbit_r[:, None]
        f = w_goal[:, None] * (goal - my) - _column(p["w_brake"]) * v

        rel0 = my - op
        dist0 = rel0.norm(dim=1)
        threat = torch.maximum(torch.sigmoid((my_d - opp_d) * 20.0), p["chase"] * torch.sigmoid((0.7 - dist0) * 15.0))
        to_target = op + _column(p["lead"]) * ov - my
        ram = to_target / to_target.norm(dim=1, keepdim=True).clamp(min=1e-3)
        f = f + (w_ram * threat)[:, None] * ram

        rel = my - op
        dist = rel.norm(dim=1).clamp(min=1e-3)
        closing = torch.relu(-((ov - v) * rel).sum(1) / dist)
        tangent = torch.stack([-rel[:, 1], rel[:, 0]], 1) / dist[:, None]
        near = torch.sigmoid((0.4 - dist) * 15.0)
        f = f + (w_dodge * near * closing)[:, None] * tangent

        noise = p["noise"] if torch.is_tensor(p["noise"]) else torch.full((B,), p["noise"], device=s.device)
        return f + noise[:, None] * torch.randn(B, 2, device=s.device)

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        opp_action = action_b if self.seat == 0 else action_a
        rel = pos_a - pos_b if self.seat == 0 else pos_b - pos_a
        toward = (rel * opp_action).sum(1) / (rel.norm(dim=1).clamp(min=1e-3) * opp_action.norm(dim=1).clamp(min=1e-3))
        self.aggression = 0.95 * self.aggression + 0.05 * (toward > 0.7).float()
        close = (rel.norm(dim=1) < 0.2).float()
        self.rammed = torch.maximum(self.rammed, close * (toward > 0.7).float())


def _column(x):
    """[B] -> [B, 1] so a per-match parameter broadcasts against [B, 2]; floats pass through."""
    return x[:, None] if torch.is_tensor(x) and x.dim() == 1 else x


def jitter(rng: np.random.Generator, base: dict, scale: float = 1.0) -> dict:
    """Perturb an archetype's weights, clipped to the range each weight keeps its meaning in."""
    p = dict(base)
    p["w_goal"] = float(np.clip(base["w_goal"] + rng.normal(0, 0.3 * scale), 0.4, 2.5))
    p["w_brake"] = float(np.clip(base["w_brake"] + rng.normal(0, 0.15 * scale), 0.05, 1.2))
    p["w_ram"] = float(np.clip(base["w_ram"] + rng.normal(0, 0.4 * scale), 0.0, 3.0))
    p["lead"] = float(np.clip(base["lead"] + rng.normal(0, 0.15 * scale), 0.0, 0.8))
    p["w_dodge"] = float(np.clip(base["w_dodge"] + rng.normal(0, 0.4 * scale), 0.0, 3.0))
    if base["orbit_r"] > 0:
        p["orbit_r"] = float(np.clip(base["orbit_r"] + rng.normal(0, 0.08 * scale), 0.0, 0.6))
    p["orbit_w"] = float(np.clip(base["orbit_w"] + rng.normal(0, 0.5 * scale), 0.0, 4.0))
    if base["chase"] > 0:
        p["chase"] = float(np.clip(base["chase"] + rng.normal(0, 0.15 * scale), 0.0, 1.0))
    p["noise"] = float(np.clip(base["noise"] + rng.normal(0, 0.01), 0.005, 0.08))
    return p


def sample_population(
    n_static: int = 350, n_condition: int = 100, n_adaptive: int = 150, n_stochastic: int = 100, seed: int = 0
) -> list[dict]:
    """A population around the archetypes, cycling through them within each family.

    Returns a list of dicts with keys name, params, family and archetype.
    """
    rng = np.random.default_rng(seed)
    archetypes = list(ARCHETYPES)
    population = []

    def add(family: str, i: int, params: dict, archetype: str) -> None:
        population.append(dict(name=f"{family}_{archetype}_{i}", params=params, family=family, archetype=archetype))

    for i in range(n_static):
        a = archetypes[i % 3]
        add("static", i, jitter(rng, ARCHETYPES[a]), a)
    for i in range(n_condition):
        a = archetypes[i % 3]
        p = jitter(rng, ARCHETYPES[a])
        p["cond_gain"] = float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1]))
        add("condition", i, p, a)
    for i in range(n_adaptive):
        a = archetypes[i % 3]
        p = jitter(rng, ARCHETYPES[a])
        p["adapt"] = 1.0
        p["grudge"] = float(rng.choice([0.0, 1.0]))
        add("adaptive", i, p, a)
    for i in range(n_stochastic):
        a = archetypes[i % 3]
        p = jitter(rng, ARCHETYPES[a])
        p["noise"] = float(rng.uniform(0.15, 0.4))
        add("stochastic", i, p, a)
    return population
