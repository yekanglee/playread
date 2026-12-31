"""Replay the 2019 human-human trials in the reference simulator (overcooked_ai, old dynamics) and check that
every recorded transition and reward is reproduced; the port is then checked against the same data by
verify_port.py. Runs in an environment with overcooked_ai_py, human_aware_rl and pandas.

For every trial and step t, the reference's get_state_transition(state_t, joint_action_t) is compared with the
recorded state_{t+1} (players, held objects, objects with soups and cooking ticks) and its sparse reward with
the recorded reward_t x 4 (the javascript game logged 5 points per soup, the simulator gives 20).

    python experiments/overcooked/replay_reference.py    # -> results/overcooked/ref_replay.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import pandas as pd
from human_aware_rl.human.data_processing_utils import json_joint_action_to_python_action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState

HUMAN_DATA = "results/overcooked/ext/overcooked_ai/src/human_aware_rl/static/human_data/cleaned"
REWARD_SCALE = 4
LAYOUTS = ["cramped_room", "asymmetric_advantages", "coordination_ring", "random0", "random3"]  # names in the data


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--human_data", default=HUMAN_DATA, help="the cleaned 2019 trials of human_aware_rl")
    p.add_argument("--out", default="results/overcooked/ref_replay.json")
    return p.parse_args()


def canonical(state: OvercookedState) -> tuple:
    """Players (position, orientation, held object) and objects (name, position, ingredients, cooking tick)."""

    def obj(o):
        if o is None:
            return None
        if o.name == "soup":
            return ("soup", tuple(o.position), tuple(sorted(o.ingredients)), o._cooking_tick)
        return (o.name, tuple(o.position))

    players = tuple((tuple(p.position), tuple(p.orientation), obj(p.held_object)) for p in state.players)
    return players, tuple(sorted(obj(o) for o in state.objects.values()))


def held_canonical(state: OvercookedState) -> tuple:
    """As canonical, without the position of held objects (bookkeeping only)."""
    players, objects = canonical(state)
    players = tuple((p, o, None if h is None else (h[0],) + tuple(h[2:])) for p, o, h in players)
    return players, objects


def main() -> None:
    a = parse_args()
    df = pd.read_pickle(os.path.join(a.human_data, "2019_hh_trials_all.pickle"))
    out = collections.OrderedDict()
    mismatches = []
    for layout in LAYOUTS:
        mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
        standard_start = held_canonical(mdp.get_standard_start_state())
        n = collections.Counter()
        reward_recorded = reward_simulated = 0
        for trial_id, trial in df[df.layout_name == layout].groupby("trial_id"):
            trial = trial.sort_values("cur_gameloop")
            states = [OvercookedState.from_dict(json.loads(s)) for s in trial.state]
            actions = [json_joint_action_to_python_action(x) for x in trial.joint_action]
            rewards = list(trial.reward)
            exact = True
            n["standard_start"] += held_canonical(states[0]) == standard_start
            for t in range(len(states) - 1):
                nxt, info = mdp.get_state_transition(states[t], actions[t])
                state_ok = held_canonical(nxt) == held_canonical(states[t + 1])
                r_sim = sum(info["sparse_reward_by_agent"])
                reward_ok = r_sim == REWARD_SCALE * rewards[t]
                n["steps"] += 1
                n["state_ok"] += state_ok
                n["reward_ok"] += reward_ok
                reward_recorded += rewards[t]
                reward_simulated += r_sim
                if not (state_ok and reward_ok):
                    exact = False
                    if len(mismatches) < 6:
                        mismatches.append((layout, trial_id, t, actions[t], rewards[t], r_sim, canonical(states[t]),
                                           canonical(nxt), canonical(states[t + 1])))  # fmt: skip
            n["trials"] += 1
            n["exact"] += exact
        out[layout] = {
            "trials": n["trials"],
            "trials_exact": n["exact"],
            "steps": n["steps"],
            "state_match": n["state_ok"] / n["steps"],
            "reward_match": n["reward_ok"] / n["steps"],
            "reward_recorded_x4": REWARD_SCALE * reward_recorded,
            "reward_simulated": reward_simulated,
            "trials_from_standard_start": n["standard_start"],
        }
        print(layout, out[layout], flush=True)
    for m in mismatches:
        print("MISMATCH", m[:6])
        print("   s_t  ", m[6])
        print("   sim  ", m[7])
        print("   rec  ", m[8])
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
