"""Choosing the second episode of a record from what the first one reveals.

Every strategy's record starts with the same first episode (probe 0); the second is chosen among the other
five probes and the reader is scored from the two. Every candidate second episode is scored in full first, so
each rule is read off the same evaluations. The rules see only the first episode:
  spread     play the inferred policy against each candidate probe and take the probe whose margin varies
             most over rollouts
  committee  the same spread summed over the three training seeds
  novelty    take the probe whose simulated match is least covered by the memory (lowest attention mass on
             the nearest stored moment)
They are compared with the random second episode (the protocol) and the best one per strategy (an oracle).

    python experiments/hill/active_read.py
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import torch
from torch import Tensor

from playread.data.hill import build_hill_data
from playread.evaluation.metrics import spearman
from playread.evaluation.results import load_truth
from playread.evaluation.rollout import payoff_table
from playread.games.hill import ACTION_DIM, make_env
from playread.models.playread import PlayRead, PlayReadPlayer, repeat_memory
from playread.strategies.hill import PROBE_NAMES, PROBES, ScriptedPolicy
from playread.utils import setup

CHECKPOINT = "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--first", type=int, default=0, help="probe of the first episode")
    p.add_argument("--repeat", type=int, default=0, help="which recorded episode of each probe")
    p.add_argument("--rollouts", type=int, default=16, help="rollouts per candidate when a rule scores it")
    p.add_argument("--candidate_condition", type=int, default=4, help="condition of the simulated candidates")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--truth", default="results/hill/truth32.pt")
    p.add_argument("--out", default="results/hill/active_read.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class TracedPlayer(PlayReadPlayer):
    """Plays as PlayReadPlayer and keeps, at every step, the attention mass on the nearest stored moment."""

    def __init__(self, model: PlayRead, memory):
        super().__init__(model, memory)
        self.concentration: list[Tensor] = []

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        m = self.model
        now = torch.cat([s, torch.zeros(s.shape[0], 2 * ACTION_DIM, device=s.device)], -1)
        query = self.buffer[:, None] if m.live_history else now[:, None, None]
        with torch.no_grad():
            _, attention = m.xattn(m.keys(query, s[:, None, m.layout.condition]), self.key_parts, self.values)
        self.concentration.append(attention.max(-1).values.mean(1)[:, 0])
        return super().__call__(s, seat)


def against_probe(model: PlayRead, memory, probe: int, n: int, rollouts: int, condition: int, device: str):
    """Inferred policies against one probe -> margins [rollouts, n] and mean attention concentration [rollouts, n]."""
    env = make_env(condition, device=device)
    opponent = ScriptedPolicy([PROBES[PROBE_NAMES[probe]]] * (n * rollouts), device)
    player = TracedPlayer(model, memory)
    with torch.no_grad():
        margin = env.match(player, opponent, n * rollouts, hard=True,
                           generator=torch.Generator(device=device).manual_seed(11 + probe))  # fmt: skip
    concentration = torch.stack(player.concentration, 0).mean(0).view(rollouts, n).cpu()
    return margin.view(rollouts, n).cpu(), concentration


def picked(score: np.ndarray, pick: np.ndarray) -> float:
    """Mean over strategies of the score of the candidate picked for each."""
    return float(np.nanmean(score[pick, np.arange(score.shape[1])]))


def summarize(out: dict, seeds: list[int], candidates: list[int], conditions: list[int]) -> dict:
    summary = {}
    for c in conditions:
        rows: dict[str, list[float]] = {}
        for s in seeds:
            if any(f"ts{s}_second{p}_c{c}" not in out for p in candidates) or f"ts{s}_rules" not in out:
                continue
            score = np.stack([np.array(out[f"ts{s}_second{p}_c{c}"]["per_strategy"]) for p in candidates])
            rule = lambda name, t: np.stack([np.array(out[f"ts{t}_rules"][name][str(p)]) for p in candidates])  # noqa: E731
            committee = np.mean([rule("spread", t) for t in seeds if f"ts{t}_rules" in out], 0)
            rows.setdefault("random", []).append(float(np.nanmean(score)))
            rows.setdefault("spread", []).append(picked(score, rule("spread", s).argmax(0)))
            rows.setdefault("committee", []).append(picked(score, committee.argmax(0)))
            rows.setdefault("novelty", []).append(picked(score, rule("novelty", s).argmax(0)))
            rows.setdefault("oracle", []).append(float(np.nanmean(score.max(0))))
            rows.setdefault("worst", []).append(float(np.nanmean(score.min(0))))
        if not rows:
            continue
        means = {k: float(np.mean(v)) for k, v in rows.items()}
        headroom = means["oracle"] - means["random"]
        means["share_of_headroom"] = {
            k: (means[k] - means["random"]) / max(1e-9, headroom) for k in ("spread", "committee", "novelty")
        }
        summary[c] = means
    return summary


def main() -> None:
    a = parse_args()
    log = setup()
    data = build_hill_data(device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    opponents = [data.population[i]["params"] for i in data.pool]
    n_test, per_probe = len(data.test_rows), data.records["state"].shape[1] // len(PROBE_NAMES)
    seeds = [int(x) for x in a.seeds.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    candidates = [p for p in range(len(PROBE_NAMES)) if p != a.first]
    first = a.first * per_probe + a.repeat
    log.info("first episode: %s; candidates %s", PROBE_NAMES[a.first], [PROBE_NAMES[p] for p in candidates])

    def record(second: int | None) -> dict:
        cols = [first] if second is None else [first, second * per_probe + a.repeat]
        return {
            k: torch.stack([data.records[k][r][cols] for r in data.test_rows])
            for k in ("state", "action", "opp_action")
        }

    def read(model: PlayRead, rec: dict, copies: int):
        with torch.no_grad():
            return repeat_memory(
                model.memory(*(rec[x].to(a.device) for x in ("state", "action", "opp_action"))), copies
            )

    out = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            out = json.load(f)
    for s in seeds:
        model = PlayRead(keys="flat", window=1, d=128, dk=64, layers=4).to(a.device)
        model.load_state_dict(torch.load(a.checkpoint.format(seed=s), map_location=a.device))
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        for p in candidates:
            memory = read(model, record(p), a.n_starts)
            for c in conditions:
                key = f"ts{s}_second{p}_c{c}"
                if key in out:
                    continue
                torch.manual_seed(8000 + 100 * s + 10 * p + c)
                with torch.no_grad():
                    pred = payoff_table(
                        partial(model.player, memory), n_test, opponents, c, a.n_starts, device=a.device
                    )
                rows = spearman(pred.numpy(), truth[c].numpy())
                out[key] = dict(per_strategy=[float(x) for x in rows], mean=float(np.nanmean(rows)))
                log.info("%s: Spearman %.4f", key, out[key]["mean"])
                with open(a.out, "w") as f:
                    json.dump(out, f, indent=1)
        if f"ts{s}_rules" not in out:
            memory = read(model, record(None), a.rollouts)
            spread, novelty = {}, {}
            for p in candidates:
                margin, concentration = against_probe(model, memory, p, n_test, a.rollouts, a.candidate_condition,
                                                      a.device)  # fmt: skip
                spread[str(p)] = [float(x) for x in margin.std(0).numpy()]
                novelty[str(p)] = [float(x) for x in -concentration.mean(0).numpy()]
            out[f"ts{s}_rules"] = dict(spread=spread, novelty=novelty)
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
            log.info("ts%d: rules scored from the first episode alone", s)

    summary = summarize(out, seeds, candidates, conditions)
    for c, v in summary.items():
        log.info("condition %d: %s", c, {k: round(x, 4) for k, x in v.items() if k != "share_of_headroom"})
        for k, x in v["share_of_headroom"].items():
            log.info("  %-10s takes %5.1f%% of the headroom of %.4f", k, 100 * x, v["oracle"] - v["random"])
    out["summary"] = {str(c): v for c, v in summary.items()}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    log.info("saved %s", a.out)


if __name__ == "__main__":
    main()
