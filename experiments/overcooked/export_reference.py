"""Export from the reference simulator (overcooked_ai, old dynamics) the arrays verify_port.py checks the port on.

Runs in an environment with overcooked_ai_py, human_aware_rl and pandas (torch is not needed):

    python experiments/overcooked/export_reference.py [human|random|all]

  <root>/human2019.npz   every step of every 2019 human-human trial: state arrays, joint action, recorded
                         reward x 4 (the javascript game logged 5 points per soup, the simulator gives 20),
                         trial, layout and player ids, the train/test split of the cleaned data, and the
                         reference featurization of both players
  <root>/ref_random.npz  reference transitions under random play, from the start state and from random human
                         states, with sparse and shaped rewards

State arrays follow the port's State: pos [., 2, 2] (x, y), ori [., 2], held [., 2], cnt [., H * W] counter
objects, pot_n and pot_tick [., n_pots], padded to the largest layout (45 cells, 2 pots).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from human_aware_rl.human.data_processing_utils import json_joint_action_to_python_action
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState

# this environment does not have torch, so the package is not installed here; only its torch-free layouts are used
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from playread.games.overcooked.layouts import DATA_NAME, GRIDS, LAYOUTS  # noqa: E402

OBJECTS = {None: 0, "onion": 1, "dish": 2, "soup": 3}
MAX_CELLS, MAX_POTS = 45, 2
STATE_KEYS = ["pos", "ori", "held", "cnt", "pot_n", "pot_tick"]
HUMAN_DATA = "results/overcooked/ext/overcooked_ai/src/human_aware_rl/static/human_data/cleaned"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="?", default="all", choices=["all", "human", "random"])
    p.add_argument("--human_data", default=HUMAN_DATA, help="the cleaned 2019 trials of human_aware_rl")
    p.add_argument("--root", default="results/overcooked")
    return p.parse_args()


def reference_mdp(layout: str) -> OvercookedGridworld:
    """The reference gridworld with the data's grid, start cells included."""
    params = {
        "start_all_orders": [{"ingredients": ["onion"] * 3}],
        "old_dynamics": True,
        "layout_name": "hh2019_" + layout,
    }
    return OvercookedGridworld.from_grid(GRIDS[layout], params)


def to_arrays(state: OvercookedState, mdp: OvercookedGridworld) -> tuple[np.ndarray, ...]:
    W = mdp.width
    pots = sorted(mdp.get_pot_locations(), key=lambda p: (p[1], p[0]))  # row-major, as the port
    pos = np.array([p.position for p in state.players])
    ori = np.array([Direction.DIRECTION_TO_INDEX[p.orientation] for p in state.players])
    held = np.array([OBJECTS[p.held_object.name if p.held_object else None] for p in state.players])
    cnt = np.zeros(MAX_CELLS, dtype=np.int64)
    pot_n = np.zeros(MAX_POTS, dtype=np.int64)
    pot_tick = -np.ones(MAX_POTS, dtype=np.int64)
    for o in state.objects.values():
        x, y = o.position
        if o.position in pots:
            k = pots.index(o.position)
            pot_n[k], pot_tick[k] = len(o.ingredients), o._cooking_tick
        else:
            assert mdp.get_terrain_type_at_pos(o.position) == "X"
            if o.name == "soup":
                assert o.is_ready and len(o.ingredients) == 3
            cnt[y * W + x] = OBJECTS[o.name]
    for p in state.players:
        if p.held_object is not None and p.held_object.name == "soup":
            assert p.held_object.is_ready
    return pos, ori, held, cnt, pot_n, pot_tick


def export_human(human_data: str, root: str) -> None:
    df = pd.read_pickle(os.path.join(human_data, "2019_hh_trials_all.pickle"))
    test_ids = set(pd.read_pickle(os.path.join(human_data, "2019_hh_trials_test.pickle")).trial_id.unique())
    train_ids = set(pd.read_pickle(os.path.join(human_data, "2019_hh_trials_train.pickle")).trial_id.unique())
    keys = STATE_KEYS + ["action", "reward", "trial", "layout", "t", "p0", "p1", "split", "feat"]
    out = {k: [] for k in keys}
    for li, layout in enumerate(LAYOUTS):
        mdp = reference_mdp(layout)
        env = OvercookedEnv.from_mdp(mdp, horizon=2000, info_level=0)
        for trial_id, trial in df[df.layout_name == DATA_NAME[layout]].groupby("trial_id"):
            trial = trial.sort_values("cur_gameloop")
            states = [OvercookedState.from_dict(json.loads(s)) for s in trial.state]
            actions = [json_joint_action_to_python_action(a) for a in trial.joint_action]
            for t, (s, a, r) in enumerate(zip(states, actions, trial.reward)):
                for key, v in zip(STATE_KEYS, to_arrays(s, mdp)):
                    out[key].append(v)
                out["action"].append([Action.ACTION_TO_INDEX[x] for x in a])
                out["reward"].append(4 * r)
                out["trial"].append(trial_id)
                out["layout"].append(li)
                out["t"].append(t)
                out["p0"].append(trial.player_0_id.iloc[0])
                out["p1"].append(trial.player_1_id.iloc[0])
                out["split"].append(0 if trial_id in train_ids else (1 if trial_id in test_ids else -1))
                out["feat"].append(np.stack(env.featurize_state_mdp(s)).astype(np.float32))
            print(layout, trial_id, len(states), flush=True)
    out = {k: np.array(v) for k, v in out.items()}
    np.savez_compressed(os.path.join(root, "human2019.npz"), **out)
    print({k: v.shape for k, v in out.items()})


def export_random(
    human_data: str, root: str, n_episodes=20, T=400, n_branches=300, T_branch=40, p_interact=0.35, seed=0
) -> None:
    rng = np.random.default_rng(seed)
    df = pd.read_pickle(os.path.join(human_data, "2019_hh_trials_all.pickle"))
    probs = np.array([(1 - p_interact) / 5] * 5 + [p_interact])
    rows = []  # (layout, episode, t, state arrays, action, sparse reward, shaped rewards)
    for li, layout in enumerate(LAYOUTS):
        mdp = reference_mdp(layout)
        human_states = df[df.layout_name == DATA_NAME[layout]].state.sample(n_branches, random_state=seed)
        starts = [("start", mdp.get_standard_start_state()) for _ in range(n_episodes)]
        starts += [("branch", OvercookedState.from_dict(json.loads(s))) for s in human_states]
        for e, (kind, s) in enumerate(starts):
            steps = T if kind == "start" else T_branch
            for t in range(steps):
                a_idx = rng.choice(6, size=2, p=probs)
                nxt, info = mdp.get_state_transition(s, tuple(Action.INDEX_TO_ACTION[i] for i in a_idx))
                rows.append(
                    (
                        li,
                        e,
                        t,
                        to_arrays(s, mdp),
                        a_idx,
                        sum(info["sparse_reward_by_agent"]),
                        info["shaped_reward_by_agent"],
                    )
                )
                s = nxt
            rows.append((li, e, steps, to_arrays(s, mdp), np.array([-1, -1]), 0, [0, 0]))  # the final state
        print(layout, len(rows), flush=True)
    out = {key: np.stack([r[3][i] for r in rows]) for i, key in enumerate(STATE_KEYS)}
    for name, i in (("layout", 0), ("episode", 1), ("t", 2), ("action", 4), ("sparse", 5), ("shaped", 6)):
        out[name] = np.array([r[i] for r in rows])
    np.savez_compressed(os.path.join(root, "ref_random.npz"), **out)
    print({k: v.shape for k, v in out.items()}, "total sparse", out["sparse"].sum(), "shaped", out["shaped"].sum())


def main() -> None:
    a = parse_args()
    if a.what in ("all", "human"):
        export_human(a.human_data, a.root)
    if a.what in ("all", "random"):
        export_random(a.human_data, a.root)


if __name__ == "__main__":
    main()
