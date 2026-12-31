"""How differently the PPO test agents act, in the units of the scripted population. Appendix on
behavioral diversity.

Every strategy acts on one common set of states drawn from the probe records, and two strategies are
compared by the mean absolute difference of their mean actions. A scripted strategy is evaluated
without noise in each of its internal modes. An agent with history also sees the opponent's last
action, so agents are evaluated with that input at zero and at the opponent action recorded with the
state. Agent actions lie in [-1, 1]; scripted actions are also given after the game's clip at the
maximum force, which is the action the game applies.

    python experiments/hill/rl_diversity.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from playread.data.hill import build_hill_data
from playread.rl.agents import load_agents
from playread.rl.diversity import agent_fingerprints, distance_summary, group_distances, scripted_fingerprints
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_states", type=int, default=512)
    p.add_argument("--n_scripted", type=int, default=1000, help="training strategies drawn for comparison")
    p.add_argument("--seed", type=int, default=0, help="population, state draw and scripted draw")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--agents", default="results/hill/rl_test", help="directory of the test agents (rl_agents.py)")
    p.add_argument("--out", default="results/hill/rl_diversity.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup()
    dev = a.device
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    S = data.records["state"]
    flat = S.reshape(-1, S.shape[-1])
    pick = torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(a.seed))[: a.n_states]
    states = flat[pick].to(dev)
    opp_actions = data.records["opp_action"].reshape(-1, 2)[pick].to(dev)

    rows = data.train_rows
    draw = torch.randperm(len(rows), generator=torch.Generator().manual_seed(a.seed + 7))[: a.n_scripted].tolist()
    scripted = scripted_fingerprints(data.params([rows[i] for i in draw]), states)
    bank, recipes, _ = load_agents(f"{a.agents}/agents.pt", dev)
    zero, recorded = agent_fingerprints(bank, states, opp_actions)
    log.info(
        "the opponent's last action changes the mean action by %.4f on average", float((recorded - zero).abs().mean())
    )

    clipped = scripted.clamp(-1, 1)
    sets = {
        "scripted_raw": scripted,
        "scripted_clipped": clipped,
        "scripted_clipped_fresh": clipped[:, : 2 * a.n_states],  # the internal mode of a fresh strategy only
        "ppo_both": torch.cat([zero, recorded], 1),
        "ppo_zero": zero,
    }
    out, distances = {}, None
    for name, X in sets.items():
        out[name], D = distance_summary(X)
        r = out[name]
        log.info(
            "%-24s n %5d  scale %.3f  p05 %.3f  median %.3f  p95 %.3f  median/scale %.2f  nearest median %.3f  "
            "min %.3f  dims %s", name, r["n"], r["scale"], r["p05"], r["median"], r["p95"], r["median_over_scale"],
            r["nn_median"], r["nn_min"], r["dims"],
        )  # fmt: skip
        if name == "ppo_both":
            distances = D
    out["by_recipe"] = group_distances(distances, [r.kind for r in recipes])
    out["by_iters"] = group_distances(distances, np.array([r.iterations for r in recipes]))
    for key in ("by_recipe", "by_iters"):
        for value, g in out[key].items():
            within = "-" if g["within"] is None else f"{g['within']:.3f}"
            log.info("%s %14s: n %3d  median within %s  to the others %.3f", key, value, g["n"], within, g["other"])
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    log.info("wrote %s", a.out)


if __name__ == "__main__":
    main()
