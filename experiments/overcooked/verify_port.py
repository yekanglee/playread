"""Check the torch port of Overcooked against the reference simulator, from the arrays export_reference.py wrote.

1. Human trials, open loop: every trial is replayed from its first recorded state with the recorded joint
   actions only (the port's state is never reset to the data), and every later state and every reward is
   compared with the recording.
2. Random play in the reference (from the start state and branching from human states), replayed the same
   way, with sparse and shaped rewards.
3. Featurization: the port's features against the reference's featurize_state on every human state.

    python experiments/overcooked/verify_port.py    # -> results/overcooked/verify.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from playread.games.overcooked.env import LAYOUTS, Overcooked, State

STATE_KEYS = {
    "pos": "pos",
    "ori": "ori",
    "held": "held",
    "counters": "cnt",
    "pot_onions": "pot_n",
    "pot_tick": "pot_tick",
}
FEATURE_GROUPS = {
    "orientation": range(0, 4),
    "held": range(4, 8),
    "closest_onion": range(8, 10),
    "closest_dish": range(12, 14),
    "closest_soup": range(14, 18),
    "serving": range(18, 20),
    "empty_counter": range(20, 22),
    "pots": range(22, 42),
    "walls": range(42, 46),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/overcooked", help="human2019.npz and ref_random.npz")
    p.add_argument("--out", default="", help="default: <root>/verify.json")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def make_state(arrays: dict, rows: np.ndarray, env: Overcooked, device: str) -> State:
    """Recorded states (padded to the largest layout) as a port State."""
    L = env.layout
    sizes = {"counters": L.n_cells, "pot_onions": L.n_pots, "pot_tick": L.n_pots}
    fields = {}
    for name, key in STATE_KEYS.items():
        x = torch.tensor(arrays[key][rows], device=device)
        fields[name] = x[:, : sizes[name]] if name in sizes else x
    return State(**fields)


def same_state(s: State, arrays: dict, rows: np.ndarray, env: Overcooked, device: str) -> torch.Tensor:
    """Per row: whether the port's state equals the recorded one."""
    ref = make_state(arrays, rows, env, device)
    ok = torch.ones(len(rows), dtype=torch.bool, device=device)
    for name in STATE_KEYS:
        ok &= (getattr(s, name) == getattr(ref, name)).reshape(len(rows), -1).all(1)
    return ok


def replay(
    arrays: dict, episode_key: str, layout_id: int, env: Overcooked, reward_key: str, device: str, shaped: bool = False
) -> dict:
    """Open-loop replay of every episode of one layout in one batch (padded to the longest episode)."""
    rows = np.flatnonzero(arrays["layout"] == layout_id)
    episodes = np.unique(arrays[episode_key][rows])
    starts, lengths = [], []
    for e in episodes:
        r = rows[arrays[episode_key][rows] == e]
        r = r[np.argsort(arrays["t"][r])]
        assert (np.diff(arrays["t"][r]) == 1).all()
        starts.append(r[0])
        lengths.append(len(r))
    starts, lengths = np.array(starts), np.array(lengths)
    s = make_state(arrays, starts, env, device)
    n_live = n_state_ok = n_reward_ok = n_shaped_ok = 0
    episode_ok = np.ones(len(episodes), dtype=bool)
    for t in range(lengths.max() - 1):
        live = (t + 1) < lengths  # episodes with a recorded state t + 1
        cur, nxt = starts + np.minimum(t, lengths - 1), starts + np.minimum(t + 1, lengths - 1)
        reward, shaped_reward = env.step(s, torch.tensor(arrays["action"][cur], device=device).clamp(min=0))
        state_ok = same_state(s, arrays, nxt, env, device).cpu().numpy()
        reward_ok = reward.cpu().numpy() == arrays[reward_key][cur]
        n_live += live.sum()
        n_state_ok += (state_ok & live).sum()
        n_reward_ok += (reward_ok & live).sum()
        if shaped:
            n_shaped_ok += ((shaped_reward.cpu().numpy() == arrays["shaped"][cur]).all(1) & live).sum()
        episode_ok &= ~live | (state_ok & reward_ok)
    out = {
        "episodes": int(len(episodes)),
        "episodes_exact": int(episode_ok.sum()),
        "transitions": int(n_live),
        "state_match": float(n_state_ok / n_live),
        "reward_match": float(n_reward_ok / n_live),
    }
    if shaped:
        out["shaped_match"] = float(n_shaped_ok / n_live)
    return out


def main() -> None:
    a = parse_args()
    torch.set_num_threads(8)
    res = {"human_open_loop": {}, "random_open_loop": {}, "features": {}}
    human = dict(np.load(os.path.join(a.root, "human2019.npz")))
    for li, name in enumerate(LAYOUTS):
        env = Overcooked(name, a.device)
        res["human_open_loop"][name] = replay(human, "trial", li, env, "reward", a.device)
        rows = np.flatnonzero(human["layout"] == li)
        feat = env.features(make_state(human, rows, env, a.device)).cpu().numpy()[:, :, :96]
        equal = np.isclose(feat, human["feat"][rows])
        groups = {g: float(equal[:, :, list(ix)].all(-1).mean()) for g, ix in FEATURE_GROUPS.items()}
        res["features"][name] = {
            "states": int(len(rows)),
            "all_96_equal": float(equal.all(-1).mean()),
            "per_group_own": groups,
        }
        print(name, res["human_open_loop"][name], res["features"][name], flush=True)
    random_path = os.path.join(a.root, "ref_random.npz")
    if os.path.exists(random_path):
        random_play = dict(np.load(random_path))
        for li, name in enumerate(LAYOUTS):
            env = Overcooked(name, a.device)
            res["random_open_loop"][name] = replay(random_play, "episode", li, env, "sparse", a.device, shaped=True)
            print(name, res["random_open_loop"][name], flush=True)
    with open(a.out or os.path.join(a.root, "verify.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
