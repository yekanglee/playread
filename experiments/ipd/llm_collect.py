"""Record a language model's matches against library strategies.

The model plays the 200-round iterated prisoner's dilemma (T=5, R=3, P=1, S=0) against each opponent;
the six probe matches become its record and the other 215 matches its truth. Decoding is greedy, so the
model is a deterministic function of the history it is shown. --rep_start 1 records a second, independent
match per opponent (seed 1), the second truth of llm_second_truth.py.

The server is OpenAI-compatible (vLLM): LLM_BASE_URL and LLM_API_KEY come from the environment.
--model axelrod:<Name> stands a library strategy in for the model, which tests the pipeline without a
server.

    LLM_BASE_URL=... python experiments/ipd/llm_collect.py --model Qwen/Qwen3-8B --tag qwen3-8b --opponents pool
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import axelrod as axl
import numpy as np

from playread.games.ipd import library_names
from playread.strategies.ipd import PROBES
from playread.strategies.ipd_llm import LanguageModel, play_match, system_prompt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="served model name, or axelrod:<strategy name>")
    p.add_argument("--tag", default="", help="directory under --out (default: the sanitized model name)")
    p.add_argument(
        "--opponents",
        default="probes",
        help="probes (the six), pool (the 221 library strategies) or a comma list of names",
    )
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--reps", type=int, default=1, help="matches per opponent run with seeds rep_start..reps-1")
    p.add_argument("--rep_start", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--no_tell_length", action="store_true", help="the prompt does not state the number of rounds")
    p.add_argument("--limit", type=int, default=0, help="cap on the number of opponents")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--prompt_variant", type=int, default=0, help="1 = the same rules in other words")
    p.add_argument("--payoff", default="5,3,1,0", help="temptation, reward, punishment, sucker")
    p.add_argument("--extra_body", default=None, help="JSON merged into every request (default: Qwen3 thinking off)")
    p.add_argument("--no_system", default=None, choices=["0", "1"], help="put the rules in the user message")
    p.add_argument("--out", default="results/llm_ipd")
    return p.parse_args()


def opponent_pool(spec: str, limit: int) -> list:
    if spec == "probes":
        names = list(PROBES)
    elif spec == "pool":
        names = library_names()
    else:
        names = [n.strip() for n in spec.split(",")]
    by_name = {s.name: s for s in axl.strategies}
    out = []
    for n in names:
        if n.startswith("Random"):
            out.append((n, lambda: axl.Random(0.5)))
        elif n in by_name:
            out.append((n, by_name[n]))
        else:
            print(f"unknown strategy: {n}", file=sys.stderr)
    return out[:limit] if limit else out


def main() -> None:
    a = parse_args()
    tag = a.tag or re.sub(r"[^A-Za-z0-9_.-]+", "_", a.model)
    out = os.path.join(a.out, tag)
    os.makedirs(out, exist_ok=True)
    t_, r_, p_, s_ = (float(v) for v in a.payoff.split(","))
    game = axl.Game(r=r_, s=s_, t=t_, p=p_)
    stand_in = a.model.split(":", 1)[1] if a.model.startswith("axelrod:") else None
    llm = None
    if stand_in is None:
        llm = LanguageModel(
            a.model,
            os.path.join(out, "raw.jsonl"),
            temperature=a.temperature,
            system=system_prompt(a.turns, (t_, r_, p_, s_), not a.no_tell_length, a.prompt_variant),
            extra_body=None if a.extra_body is None else json.loads(a.extra_body),
            no_system=None if a.no_system is None else a.no_system == "1",
        )

    def me():
        return {s.name: s for s in axl.strategies}[stand_in]() if stand_in else llm.player()

    pool = opponent_pool(a.opponents, a.limit)
    print(f"model={a.model} opponents={len(pool)} turns={a.turns} reps={a.reps} workers={a.workers}", flush=True)
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {
            ex.submit(play_match, me(), f(), a.turns, r, game): (n, r)
            for n, f in pool
            for r in range(a.rep_start, a.reps)
        }
        for i, fu in enumerate(as_completed(futs), 1):
            n, r = futs[fu]
            x, y, s0, s1 = fu.result()
            rows.append((n, r, x, y, s0, s1))
            if i % 5 == 0 or i == len(futs):
                calls, fail = (llm.calls, llm.fail) if llm else (0, 0)
                print(
                    f"  [{i}/{len(futs)}] {n:<28} rep{r} llm={s0:.2f} opp={s1:.2f} coop={1 - x.mean():.2f}  "
                    f"calls={calls} fail={fail}  {time.time() - t0:.0f}s",
                    flush=True,
                )
    rows.sort(key=lambda row: (row[0], row[1]))
    np.savez(
        os.path.join(out, "matches.npz"),
        model=a.model,
        opp=np.array([x[0] for x in rows]),
        rep=np.array([x[1] for x in rows]),
        llm_defect=np.stack([x[2] for x in rows]),
        opp_defect=np.stack([x[3] for x in rows]),
        llm_score=np.array([x[4] for x in rows]),
        opp_score=np.array([x[5] for x in rows]),
        turns=a.turns,
        tell_length=not a.no_tell_length,
        temperature=a.temperature,
        prompt_variant=a.prompt_variant,
        payoff=np.array([t_, r_, p_, s_]),
        parse_fail=llm.fail if llm else 0,
        calls=llm.calls if llm else 0,
    )
    print(f"saved {out}/matches.npz ({len(rows)} matches)", flush=True)


if __name__ == "__main__":
    main()
