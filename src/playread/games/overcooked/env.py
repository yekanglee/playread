"""Overcooked as a batched torch environment.

A port of the reference simulator overcooked_ai with ``old_dynamics=True``: a pot starts cooking by itself
when its third onion goes in, which is the dynamics of the 2019 human-human data. The port reproduces every
recorded state and reward of the human trials and of random play in the reference
(experiments/overcooked/verify_port.py).

Conventions follow the reference. Positions are (x, y) with x the column. Actions are 0 N, 1 S, 2 E, 3 W,
4 STAY and 5 INTERACT, and orientations use the first four. Held and counter objects are 0 none, 1 onion,
2 dish and 3 soup (ready, three onions).

One step, as OvercookedGridworld.get_state_transition:

1. interacts, player 0 first and then player 1 on the updated state, each on the cell it faces;
2. moves: a direction turns the player and moves it if the target is floor; players that would end on the
   same cell or swap cells keep their old positions (and their new orientations);
3. a full idle pot starts cooking, a cooking pot ticks, and its soup is ready after COOK_TIME ticks.

A delivered soup gives SOUP_REWARD to the team. Shaped rewards per player are the reference's
BASE_REW_SHAPING_PARAMS: an onion into a pot 3, a useful dish pickup 3, a soup pickup 5.

A batch holds games of one layout.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from playread.games.overcooked.layouts import GRIDS, LAYOUTS

FLOOR, COUNTER, POT, ONION_DISPENSER, DISH_DISPENSER, SERVE, TOMATO_DISPENSER = range(7)
TERRAIN = {
    " ": FLOOR,
    "X": COUNTER,
    "P": POT,
    "O": ONION_DISPENSER,
    "D": DISH_DISPENSER,
    "S": SERVE,
    "T": TOMATO_DISPENSER,
}
NONE, ONION, DISH, SOUP = range(4)
N_ACTIONS = 6
STAY, INTERACT = 4, 5
DIRECTIONS = [(0, -1), (0, 1), (1, 0), (-1, 0)]
COOK_TIME = 20
SOUP_REWARD = 20
SHAPED_REWARD = {"pot": 3, "dish": 3, "soup": 5}
N_FEATURES = 104  # the reference's 96 and 8 on objects lying on counters
INF = 10**6

__all__ = ["LAYOUTS", "N_ACTIONS", "N_FEATURES", "Layout", "Overcooked", "OvercookedPolicy", "State", "rollout"]


class Layout:
    """Static tensors of one layout and the shortest motion costs used by the featurization."""

    def __init__(self, name: str, device: torch.device | str = "cpu"):
        rows = GRIDS[name]
        self.name, self.device = name, device
        self.height, self.width = len(rows), len(rows[0])
        self.start: list[tuple[int, int]] = [(0, 0), (0, 0)]
        terrain = np.zeros((self.height, self.width), dtype=np.int64)
        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                if c in "12":
                    self.start[int(c) - 1] = (x, y)
                    c = " "
                terrain[y, x] = TERRAIN[c]
        self.terrain_np = terrain.reshape(-1)
        self.terrain = torch.tensor(self.terrain_np, device=device)
        self.pot_cells = [int(c) for c in np.flatnonzero(self.terrain_np == POT)]  # row-major, as the reference
        self.n_pots = len(self.pot_cells)
        pot_index = -np.ones(self.n_cells, dtype=np.int64)
        pot_index[self.pot_cells] = np.arange(self.n_pots)
        self.pot_index = torch.tensor(pot_index, device=device)
        self.directions = torch.tensor(DIRECTIONS, device=device)  # [4, 2] (dx, dy)
        self.xy = torch.tensor([[c % self.width, c // self.width] for c in range(self.n_cells)], device=device)
        self.cost = torch.tensor(self._motion_costs(), device=device)
        self.walls = torch.tensor(self._walls(), device=device)

    @property
    def n_cells(self) -> int:
        return self.height * self.width

    def cell(self, xy: Tensor) -> Tensor:
        return xy[..., 1] * self.width + xy[..., 0]

    def _inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _motion_costs(self) -> np.ndarray:
        """cost[pos * 4 + orientation, c]: fewest actions from a player state to one facing cell c (the
        reference's MotionPlanner.min_cost_to_feature without its +1), INF if no such state is reachable."""
        W, t = self.width, self.terrain_np
        nodes = [(c, o) for c in range(self.n_cells) if t[c] == FLOOR for o in range(4)]
        index = {node: i for i, node in enumerate(nodes)}

        def successors(node):
            c, _ = node
            x, y = c % W, c // W
            out = []
            for a, (dx, dy) in enumerate(DIRECTIONS):
                nc = (y + dy) * W + x + dx
                out.append((nc, a) if self._inside(x + dx, y + dy) and t[nc] == FLOOR else (c, a))
            return out

        dist = np.full((len(nodes), len(nodes)), INF, dtype=np.int64)
        for s in range(len(nodes)):
            dist[s, s] = 0
            queue = deque([s])
            while queue:
                u = queue.popleft()
                for v in successors(nodes[u]):
                    j = index[v]
                    if dist[s, j] == INF:
                        dist[s, j] = dist[s, u] + 1
                        queue.append(j)
        rows = [c * 4 + o for c, o in nodes]
        cost = np.full((self.n_cells * 4, self.n_cells), INF, dtype=np.int64)
        for c in range(self.n_cells):
            if t[c] == FLOOR:
                continue
            x, y = c % W, c // W
            goals = [  # stand on a floor neighbour and face the cell
                index[((y - dy) * W + x - dx, o)]
                for o, (dx, dy) in enumerate(DIRECTIONS)
                if self._inside(x - dx, y - dy) and t[(y - dy) * W + x - dx] == FLOOR
            ]
            if goals:
                cost[rows, c] = dist[:, goals].min(1)
        return cost

    def _walls(self) -> list[list[int]]:
        """For every cell, whether each of the four neighbours is not floor."""
        W, t = self.width, self.terrain_np

        def wall(x: int, y: int) -> int:
            return int(not self._inside(x, y) or t[y * W + x] != FLOOR)

        return [[wall(c % W + dx, c // W + dy) for dx, dy in DIRECTIONS] for c in range(self.n_cells)]


@dataclass
class State:
    """A batch of games: pos [B, 2, 2] (x, y), ori [B, 2], held [B, 2], counters [B, H * W] (object on each
    cell), pot_onions and pot_tick [B, n_pots] (tick -1 while not cooking), t (shared step counter)."""

    pos: Tensor
    ori: Tensor
    held: Tensor
    counters: Tensor
    pot_onions: Tensor
    pot_tick: Tensor
    t: int = 0

    def clone(self) -> State:
        tensors = (self.pos, self.ori, self.held, self.counters, self.pot_onions, self.pot_tick)
        return State(*(x.clone() for x in tensors), self.t)

    def index(self, i) -> State:
        tensors = (self.pos, self.ori, self.held, self.counters, self.pot_onions, self.pot_tick)
        return State(*(x[i] for x in tensors), self.t)


class Overcooked:
    def __init__(self, layout: str | Layout, device: torch.device | str = "cpu", horizon: int = 400):
        self.layout = Layout(layout, device) if isinstance(layout, str) else layout
        self.device, self.horizon = device, horizon

    def reset(self, n: int) -> State:
        L, d = self.layout, self.device
        pos = torch.tensor(L.start, device=d).unsqueeze(0).repeat(n, 1, 1)
        zeros = torch.zeros(n, 2, dtype=torch.long, device=d)
        return State(
            pos,
            zeros,
            zeros.clone(),
            torch.zeros(n, L.n_cells, dtype=torch.long, device=d),
            torch.zeros(n, L.n_pots, dtype=torch.long, device=d),
            -torch.ones(n, L.n_pots, dtype=torch.long, device=d),
        )

    def step(self, s: State, action: Tensor) -> tuple[Tensor, Tensor]:
        """Advance s in place. action [B, 2] -> sparse team reward [B], shaped reward per player [B, 2]."""
        L = self.layout
        B = action.shape[0]
        rows = torch.arange(B, device=action.device)
        reward = torch.zeros(B, device=action.device)
        shaped = torch.zeros(B, 2, device=action.device)
        # pot states before any interact, as the reference uses them for the dish-pickup shaping
        n_busy_pots = ((s.pot_tick >= 0) | ((s.pot_onions > 0) & (s.pot_onions < 3))).sum(1)
        for i in (0, 1):
            interact = action[:, i] == INTERACT
            faced = L.cell(s.pos[:, i] + L.directions[s.ori[:, i]])
            terrain = L.terrain[faced]
            held = s.held[:, i]
            on_counter = s.counters.gather(1, faced[:, None])[:, 0]
            put = interact & (terrain == COUNTER) & (held != NONE) & (on_counter == NONE)
            take = interact & (terrain == COUNTER) & (held == NONE) & (on_counter != NONE)
            new_counter = torch.where(put, held, torch.where(take, torch.zeros_like(on_counter), on_counter))
            s.counters.scatter_(1, faced[:, None], new_counter[:, None])
            new_held = torch.where(put, torch.zeros_like(held), torch.where(take, on_counter, held))
            onion = interact & (terrain == ONION_DISPENSER) & (held == NONE)
            dish = interact & (terrain == DISH_DISPENSER) & (held == NONE)
            partner_dish = (s.held[:, 1 - i] == DISH).long()
            useful = ((s.counters == DISH).sum(1) == 0) & (partner_dish < n_busy_pots)
            shaped[:, i] += SHAPED_REWARD["dish"] * (dish & useful).float()
            new_held = torch.where(onion, torch.full_like(held, ONION), new_held)
            new_held = torch.where(dish, torch.full_like(held, DISH), new_held)
            pot = L.pot_index[faced].clamp(min=0)
            onions, tick = s.pot_onions[rows, pot], s.pot_tick[rows, pot]
            at_pot = interact & (terrain == POT)
            soup = at_pot & (held == DISH) & (tick >= COOK_TIME)
            add = at_pot & (held == ONION) & (tick < 0) & (onions < 3)
            s.pot_onions[rows, pot] = torch.where(soup, torch.zeros_like(onions), torch.where(add, onions + 1, onions))
            s.pot_tick[rows, pot] = torch.where(soup, -torch.ones_like(tick), tick)
            new_held = torch.where(
                soup, torch.full_like(held, SOUP), torch.where(add, torch.zeros_like(held), new_held)
            )
            shaped[:, i] += SHAPED_REWARD["soup"] * soup.float() + SHAPED_REWARD["pot"] * add.float()
            deliver = interact & (terrain == SERVE) & (held == SOUP)
            new_held = torch.where(deliver, torch.zeros_like(held), new_held)
            reward += SOUP_REWARD * deliver.float()
            s.held[:, i] = new_held

        move = action < 4
        target = s.pos + L.directions[action.clamp(max=3)]
        tx, ty = target[..., 0], target[..., 1]
        inside = (tx >= 0) & (tx < L.width) & (ty >= 0) & (ty < L.height)
        target_cell = L.cell(target.clamp(min=0)).clamp(max=L.n_cells - 1)
        free = move & inside & (L.terrain[target_cell] == FLOOR)
        new_pos = torch.where(free[..., None], target, s.pos)
        same = (new_pos[:, 0] == new_pos[:, 1]).all(-1)
        swap = (new_pos[:, 0] == s.pos[:, 1]).all(-1) & (new_pos[:, 1] == s.pos[:, 0]).all(-1)
        s.pos = torch.where((same | swap)[:, None, None], s.pos, new_pos)
        s.ori = torch.where(move, action, s.ori)

        start = (s.pot_tick < 0) & (s.pot_onions == 3)
        s.pot_tick = torch.where(start, torch.zeros_like(s.pot_tick), s.pot_tick)
        cooking = (s.pot_tick >= 0) & (s.pot_tick < COOK_TIME)
        s.pot_tick = s.pot_tick + cooking.long()
        s.t += 1
        return reward, shaped

    def _closest(self, pose: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """pose [B] (cell * 4 + orientation), mask [B, H * W] candidate cells -> (found [B], cell [B]).

        Ties go to the first cell in row-major order, as the reference's strict < over its location list.
        """
        cost = self.layout.cost[pose]
        cost = torch.where(mask, cost, torch.full_like(cost, INF))
        cell = cost.argmin(1)
        return cost.gather(1, cell[:, None])[:, 0] < INF, cell

    def features(self, s: State) -> Tensor:
        """Egocentric features of both players [B, 2, N_FEATURES].

        Row i holds the reference's featurize_state for player i (its own 46 numbers, the other player's 46,
        their position difference and its own position) followed by 8 numbers the reference lacks: the offsets
        to the closest counter holding an onion, a dish and a soup, and to the closest empty counter (0, 0 when
        none is reachable).
        """
        L = self.layout
        B, d = s.pos.shape[0], s.pos.device
        is_counter = (L.terrain == COUNTER)[None].expand(B, -1)
        pot_ready = s.pot_tick >= COOK_TIME
        pot_cooking = (s.pot_tick >= 0) & ~pot_ready
        pot_empty = s.pot_onions == 0
        pot_full = (s.pot_onions == 3) | (s.pot_tick >= 0)
        pot_cells = torch.tensor(L.pot_cells, device=d)
        zeros2 = torch.zeros(B, 2, device=d)
        nothing = torch.zeros(B, dtype=torch.bool, device=d)

        own, counter_feats = [], []
        for i in (0, 1):
            pos, held = s.pos[:, i], s.held[:, i]
            pose = L.cell(pos) * 4 + s.ori[:, i]

            def offset(found, cell, holding, pos=pos):
                delta = (L.xy[cell] - pos).float()
                return torch.where((found & ~holding)[:, None], delta, torch.zeros_like(delta))

            def closest(terrain, pose=pose):
                return self._closest(pose, (L.terrain == terrain)[None].expand(B, -1))

            # held objects in the reference's order: onion, soup, dish, tomato
            held_onehot = torch.stack(
                [held == ONION, held == SOUP, held == DISH, torch.zeros_like(held, dtype=torch.bool)], 1
            )
            # The reference plans without counters as goals, so objects on counters and empty counters are never
            # "closest": onions and dishes come from dispensers, and the closest soup and empty counter are 0.
            parts = [
                F.one_hot(s.ori[:, i], 4).float(),
                held_onehot.float(),
                offset(*closest(ONION_DISPENSER), held == ONION),
                zeros2,  # tomato
                offset(*closest(DISH_DISPENSER), held == DISH),
                zeros2,  # soup
                torch.where(held == SOUP, 3.0, 0.0)[:, None],  # onions in the held soup
                torch.zeros(B, 1, device=d),  # tomatoes in the held soup
                offset(*closest(SERVE), nothing),
                zeros2,  # empty counter
            ]
            counter_offsets = [
                offset(*self._closest(pose, is_counter & (s.counters == obj)), nothing)
                for obj in (ONION, DISH, SOUP, NONE)
            ]
            counter_feats.append(torch.cat(counter_offsets, 1))

            # the two closest pots, ties broken in row-major order
            pot_cost = L.cost[pose][:, pot_cells]
            order = torch.sort(pot_cost, dim=1, stable=True).indices
            for k in range(2):
                if k >= L.n_pots:
                    parts.append(torch.zeros(B, 10, device=d))
                    continue
                pk = order[:, k, None]
                reachable = pot_cost.gather(1, pk)[:, 0] < INF
                tick = s.pot_tick.gather(1, pk)[:, 0]
                remaining = torch.where(tick >= 0, (COOK_TIME - tick).clamp(min=0), torch.zeros_like(tick))
                status = torch.stack(
                    [
                        torch.ones(B, device=d),
                        pot_empty.gather(1, pk)[:, 0].float(),
                        pot_full.gather(1, pk)[:, 0].float(),
                        pot_cooking.gather(1, pk)[:, 0].float(),
                        pot_ready.gather(1, pk)[:, 0].float(),
                        s.pot_onions.gather(1, pk)[:, 0].float(),
                        torch.zeros(B, device=d),  # tomatoes
                        remaining.float(),
                    ],
                    1,
                )
                delta = (L.xy[pot_cells[pk[:, 0]]] - pos).float()
                parts.append(torch.cat([status, delta], 1) * reachable[:, None].float())
            parts.append(L.walls[L.cell(pos)].float())
            own.append(torch.cat(parts, 1))

        rel = (s.pos[:, 1] - s.pos[:, 0]).float()
        seat0 = torch.cat([own[0], own[1], rel, s.pos[:, 0].float(), counter_feats[0]], 1)
        seat1 = torch.cat([own[1], own[0], -rel, s.pos[:, 1].float(), counter_feats[1]], 1)
        return torch.stack([seat0, seat1], 1)


class OvercookedPolicy(Protocol):
    """What `rollout` needs from a player: reset for a batch, act at one seat, observe the joint action."""

    def reset(self, n: int) -> None: ...

    def act(self, features: Tensor, state: State, seat: int, generator: torch.Generator | None = None) -> Tensor: ...

    def observe(self, own_action: Tensor, partner_action: Tensor, state: State) -> None: ...


def rollout(
    env: Overcooked,
    policies: tuple[OvercookedPolicy, OvercookedPolicy],
    n_games: int,
    generator: torch.Generator | None = None,
    record: bool = False,
    horizon: int | None = None,
    seat0_half: bool = False,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Play n_games games with policies[0] at seat 0 and policies[1] at seat 1.

    Returns the team score [n_games] and, if record, features [n, T, 2, N_FEATURES] (with seat0_half only
    seat 0's, in half precision: [n, T, N_FEATURES]), actions [n, T, 2] and rewards [n, T].
    """
    T = horizon or env.horizon
    s = env.reset(n_games)
    score = torch.zeros(n_games, device=env.device)
    for p in policies:
        p.reset(n_games)
    feats, actions, rewards = [], [], []
    for _ in range(T):
        x = env.features(s)
        a = torch.stack([policies[0].act(x[:, 0], s, 0, generator), policies[1].act(x[:, 1], s, 1, generator)], 1)
        r, _ = env.step(s, a)
        policies[0].observe(a[:, 0], a[:, 1], s)
        policies[1].observe(a[:, 1], a[:, 0], s)
        score += r
        if record:
            feats.append(x[:, 0].half() if seat0_half else x)
            actions.append(a)
            rewards.append(r)
    if record:
        return score, {
            "feat": torch.stack(feats, 1),
            "action": torch.stack(actions, 1),
            "reward": torch.stack(rewards, 1),
        }
    return score
