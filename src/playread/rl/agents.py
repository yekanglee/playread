"""Training recipes of the PPO agents and the files that hold them.

A recipe fixes what an agent trains against: one scripted training strategy (single), the same with
another seed (single-reseed), one strategy in one condition (single-1cond), mixtures of 4 strategies of
one archetype, 16 or 64 strategies, snapshots of itself, or itself and 16 strategies. Opponents are
drawn from training strategies outside the evaluation pool, and training lengths from 15 to 300 PPO
iterations.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import torch

from playread.data.hill import stratum
from playread.games.hill import TRAIN_CONDITIONS
from playread.rl.ppo import AgentBank, TrainingSpec

RECIPES = ("single", "single-reseed", "single-1cond", "mix4-arch", "mix16", "mix64", "self", "self+mix16")
ITERATIONS = (15, 30, 60, 150, 300)
ITERATION_WEIGHTS = (0.1, 0.1, 0.2, 0.25, 0.35)
# The order in which single-opponent recipes cycle through the families (static strategies by archetype).
FAMILY_ORDER = ("adaptive", "camper", "orbiter", "pusher", "condition", "stochastic")
# The 90 agents that are read (Table 11) and the 300 that expand the training population (Table 12).
TEST_COUNTS = {"single": 26, "single-reseed": 6, "single-1cond": 12, "mix4-arch": 10, "mix16": 10, "mix64": 10,
               "self": 8, "self+mix16": 8}  # fmt: skip
TRAIN_COUNTS = {"single": 80, "single-reseed": 20, "single-1cond": 40, "mix4-arch": 34, "mix16": 34, "mix64": 34,
                "self": 29, "self+mix16": 29}  # fmt: skip


@dataclass
class AgentRecipe:
    """One agent: its recipe, scripted opponents (population indices), conditions, PPO iterations,
    initialization seed, whether it sees the opponent's last action, and its share of self-play."""

    kind: str
    opponents: list[int]
    conditions: list[int]
    iterations: int
    seed: int
    history: int
    self_play: float = 0.0

    def training_spec(self, population: Sequence[dict]) -> TrainingSpec:
        return TrainingSpec(
            [population[j]["params"] for j in self.opponents], list(self.conditions), self.iterations, self.self_play
        )


def draw_recipes(
    population: Sequence[dict],
    allowed: Sequence[int],
    counts: dict[str, int],
    *,
    seed: int,
    first_seed: int,
    single_excluded: Iterable[int] = (),
) -> list[AgentRecipe]:
    """Recipes in the order of RECIPES, `counts[kind]` of each.

    Opponents come from `allowed` (population indices); single-opponent recipes never use a strategy in
    `single_excluded`. Agent i gets initialization seed first_seed + i. Single-reseed agents copy the
    opponent, length and history of the first single agents, so only their seed differs.
    """
    rng = np.random.default_rng(seed)
    excluded = set(single_excluded)
    by_family, by_archetype = {}, {}
    for j in allowed:
        if j not in excluded:
            by_family.setdefault(stratum(population[j]), []).append(j)
        by_archetype.setdefault(population[j]["archetype"], []).append(j)
    families = [f for f in FAMILY_ORDER if f in by_family]
    archetypes = sorted(by_archetype)
    conditions = list(TRAIN_CONDITIONS)
    weights = np.array(ITERATION_WEIGHTS)
    recipes: list[AgentRecipe] = []

    def add(kind, opponents, conds, self_play=0.0, iterations=None, history=None):
        if iterations is None:
            iterations = int(rng.choice(ITERATIONS, p=weights / weights.sum()))
        if history is None:
            history = int(rng.integers(2))
        recipes.append(
            AgentRecipe(kind, [int(j) for j in opponents], [int(c) for c in conds], int(iterations),
                        first_seed + len(recipes), int(history), float(self_play))
        )  # fmt: skip

    for i in range(counts["single"]):
        add("single", [rng.choice(by_family[families[i % len(families)]])], conditions)
    for i in range(counts["single-reseed"]):
        r = recipes[i]
        add("single-reseed", r.opponents, conditions, iterations=r.iterations, history=r.history)
    for i in range(counts["single-1cond"]):
        add("single-1cond", [rng.choice(by_family[families[i % len(families)]])], [conditions[i % len(conditions)]])
    for i in range(counts["mix4-arch"]):
        add("mix4-arch", rng.choice(by_archetype[archetypes[i % 3]], 4, replace=False), conditions)
    for i in range(counts["mix16"]):
        add("mix16", rng.choice(allowed, 16, replace=False),
            conditions if i % 2 == 0 else sorted(rng.choice(conditions, 2, replace=False)))  # fmt: skip
    for _ in range(counts["mix64"]):
        add("mix64", rng.choice(allowed, 64, replace=False), conditions)
    for _ in range(counts["self"]):
        add("self", [], conditions, self_play=1.0)
    for _ in range(counts["self+mix16"]):
        add("self+mix16", rng.choice(allowed, 16, replace=False), conditions, self_play=0.5)
    return recipes


def validation_split(recipes: Sequence[AgentRecipe], n_val: int, seed: int = 2424) -> list[int]:
    """Indices of n_val validation agents. Single-opponent agents with a reseeded twin are left out, so no
    validation agent shares its opponent with a training agent of the same recipe."""
    n_twins = sum(r.kind == "single-reseed" for r in recipes)
    candidates = [
        i for i, r in enumerate(recipes) if r.kind != "single-reseed" and not (r.kind == "single" and i < n_twins)
    ]
    return sorted(int(i) for i in np.random.default_rng(seed).choice(candidates, n_val, replace=False))


def save_agents(path: str, states: list[dict], recipes: Sequence[AgentRecipe], **extra) -> None:
    torch.save(dict(states=states, recipes=[asdict(r) for r in recipes], **extra), path)


def load_agents(path: str, device: torch.device | str = "cpu") -> tuple[AgentBank, list[AgentRecipe], dict]:
    """The agents of a file as a frozen bank, their recipes and the rest of the file."""
    saved = torch.load(path, weights_only=False)
    bank = AgentBank.from_agent_states(saved["states"]).to(device).eval()
    bank.requires_grad_(False)
    return bank, [AgentRecipe(**r) for r in saved["recipes"]], saved
