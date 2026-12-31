"""Behavioral-cloning human proxies for the Overcooked populations.

The proxies follow Carroll et al. (2019): an MLP 64 x 64 on the featurization, 100 epochs, the unstuck rule at
play time. Per layout the single-player trajectories of the 2019 human-human data are split by the data's own
train/test split of trials:

  train  train-split players: cloned on all of them (3 seeds), on every single trajectory, and on 30
         distinct random subsets of each size 2, 3, 4, 6 and 8
  pool   train-split players: 50 further subsets (sizes 2 to 8), each distinct from every train subset
  probe  train-split players: cloned on all of them, and on one further subset of 4
  test   test-split players only: 50 distinct subsets of size 2, 3, 4 or 6 (all of them when fewer exist),
         2 seeds each

Every proxy's self-play score is stored with it. Reads <root>/human2019.npz (export_reference.py) and writes
<out_dir>/bc2_<layout>.pt.

    python experiments/overcooked/train_proxies.py
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import torch

from playread.games.overcooked.env import LAYOUTS, Overcooked, State
from playread.strategies.overcooked import PolicyBank, actor_states, play_pairs, train_bc
from playread.utils import setup

GROUP_SIZES = (2, 3, 4, 6, 8)


def human_trajectories(human: dict, layout_id: int, env: Overcooked) -> dict[tuple[int, int], dict]:
    """(trial, seat) -> split, player id, features [n, N_FEATURES] and actions [n] of one player in one trial."""
    rows = np.flatnonzero(human["layout"] == layout_id)
    L = env.layout

    def field(key, size=None):
        x = torch.tensor(human[key][rows], device=env.device)
        return x if size is None else x[:, :size]

    s = State(field("pos"), field("ori"), field("held"), field("cnt", L.n_cells), field("pot_n", L.n_pots),
              field("pot_tick", L.n_pots))  # fmt: skip
    feats = env.features(s).cpu()
    actions = torch.tensor(human["action"][rows])
    trial, split = human["trial"][rows], human["split"][rows]
    out = {}
    for tid in np.unique(trial):
        m = np.flatnonzero(trial == tid)
        for seat in (0, 1):
            out[(int(tid), seat)] = {
                "split": int(split[m[0]]),
                "human": int(human["p0" if seat == 0 else "p1"][rows][m[0]]),
                "obs": feats[m, seat],
                "act": actions[m, seat],
            }
    return out


def proxy_specs(train: list, test: list, rng: np.random.Generator) -> list[tuple]:
    """(role, size, trajectories, seed) of every proxy of one layout."""
    specs = [("train", len(train), tuple(train), s) for s in range(3)]
    specs += [("train", 1, (t,), 0) for t in train]
    used = set()

    def draw(keys, k):
        for _ in range(1000):
            sub = tuple(sorted(keys[j] for j in rng.choice(len(keys), size=k, replace=False)))
            if sub not in used:
                return sub
        return None

    for k in GROUP_SIZES:
        for _ in range(30):
            sub = draw(train, min(k, len(train)))
            if sub is not None:
                used.add(sub)
                specs.append(("train", k, sub, 0))
    for j in range(50):
        k = GROUP_SIZES[j % 5]
        sub = draw(train, min(k, len(train)))
        if sub is not None:
            used.add(sub)
            specs.append(("pool", k, sub, 7))
    specs.append(("probe", len(train), tuple(train), 100))
    sub = draw(train, 4)
    used.add(sub)
    specs.append(("probe", 4, sub, 101))
    candidates = [tuple(c) for k in (2, 3, 4, 6) if k <= len(test) for c in itertools.combinations(test, k)]
    for sub in [candidates[i] for i in rng.permutation(len(candidates))[:50]]:
        specs += [("test", len(sub), sub, 200), ("test", len(sub), sub, 201)]
    assert all(set(sp[2]) <= set(test) for sp in specs if sp[0] == "test")
    assert all(set(sp[2]) <= set(train) for sp in specs if sp[0] != "test")
    return specs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layouts", default=",".join(LAYOUTS))
    p.add_argument("--games", type=int, default=16, help="self-play games per proxy")
    p.add_argument("--root", default="results/overcooked", help="where human2019.npz is")
    p.add_argument("--out_dir", default="results/overcooked/p2")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    human = dict(np.load(os.path.join(a.root, "human2019.npz")))
    os.makedirs(a.out_dir, exist_ok=True)
    for li, name in enumerate(LAYOUTS):
        if name not in a.layouts.split(","):
            continue
        out = os.path.join(a.out_dir, f"bc2_{name}.pt")
        if os.path.exists(out):
            log.info("%s exists", out)
            continue
        env = Overcooked(name, a.device)
        trajs = human_trajectories(human, li, env)
        train = sorted(k for k, v in trajs.items() if v["split"] == 0)
        test = sorted(k for k, v in trajs.items() if v["split"] == 1)
        specs = proxy_specs(train, test, np.random.default_rng(100 + li))
        n_role = {r: sum(sp[0] == r for sp in specs) for r in ("train", "pool", "probe", "test")}
        log.info(f"{name}: {len(train)} train / {len(test)} test trajectories -> {n_role}")

        # one call per (role, size), so that each group gets the same number of passes over its own data
        groups: dict[tuple, list[int]] = {}
        for i, sp in enumerate(specs):
            groups.setdefault(sp[:2], []).append(i)
        states = [None] * len(specs)
        for ix in groups.values():
            obs = [torch.cat([trajs[t]["obs"] for t in specs[i][2]]) for i in ix]
            act = [torch.cat([trajs[t]["act"] for t in specs[i][2]]) for i in ix]
            seeds = [10000 * li + 97 * i + specs[i][3] for i in ix]
            bank, _ = train_bc(obs, act, seeds=seeds, device=a.device, epochs=100)
            for j, i in enumerate(ix):
                states[i] = bank.agent_state(j)

        bank = PolicyBank.from_states(actor_states(states), a.device)
        ids = torch.arange(len(specs))
        stuck = torch.ones(len(specs), dtype=torch.bool, device=a.device)
        self_play = play_pairs(name, bank, stuck, ids, ids, a.games, a.device).float().mean(1)
        meta = [
            {
                "role": role,
                "size": size,
                "trajs": list(sub),
                "humans": sorted({trajs[t]["human"] for t in sub}),
                "seed": seed,
                "sp": float(self_play[i]),
            }
            for i, (role, size, sub, seed) in enumerate(specs)
        ]
        for role in ("train", "pool", "probe", "test"):
            v = np.array([m["sp"] for m in meta if m["role"] == role])
            log.info(
                f"{name} {role}: {len(v)} proxies, self-play mean {v.mean():.1f} (min {v.min():.0f}, max {v.max():.0f})"
            )
        torch.save({"layout": name, "meta": meta, "states": actor_states(states)}, out)
    log.info("done")


if __name__ == "__main__":
    main()
