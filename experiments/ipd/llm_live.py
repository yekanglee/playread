"""Live language-model matches after the predictions were frozen: replay, written opponents, model pairs.

The prompt, decoding and parsing are those of llm_collect.py, which recorded every match the reader has
seen. Before anything is played the prompt is checked against the stored requests of the original
collection (raw.jsonl), and the run stops on a mismatch.

    --mode replay   the model plays the six probes again (seed 0, as recorded); reports the share of its
                    moves equal to the recorded ones, match by match
    --mode tables   the written opponents frozen in the prediction file for model A, each --reps times
    --mode pair     model A against model B, --reps times

The servers come from the environment: LLM_BASE_URL (model A), LLM_BASE_URL_B (model B, default
LLM_BASE_URL) and LLM_API_KEY. Writes <out>/live/<mode>_<tag_a>[_vs_<tag_b>]/matches.npz.

    LLM_BASE_URL=... python experiments/ipd/llm_live.py --mode pair --tag_a qwen3-8b --model_a Qwen/Qwen3-8B \\
        --tag_b gemma2-9b --model_b google/gemma-2-9b-it
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import axelrod as axl
import numpy as np

from playread.strategies.ipd import PROBES
from playread.strategies.ipd_llm import C, D, LanguageModel, play_match, user_prompt

TURNS = 200


class MemoryTable(axl.Player):
    """A deterministic memory-n table (search.ipd convention): entry 0 is the first move, 1 + j the move
    after the joint move j = 2 * own + opponent at t-1, with memory two 5 + 4 j(t-2) + j(t-1) from turn 2
    on. An entry of 1 defects."""

    classifier = {
        "memory_depth": 2,
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, table, n_memory: int, label: str):
        super().__init__()
        self.table, self.n_memory, self.name = [int(x) for x in table], int(n_memory), f"Table({label})"

    def strategy(self, opponent):
        t = len(self.history)
        if t == 0:
            e = 0
        else:
            j1 = 2 * (self.history[-1] == D) + (opponent.history[-1] == D)
            if self.n_memory == 1 or t == 1:
                e = 1 + j1
            else:
                e = 5 + 4 * (2 * (self.history[-2] == D) + (opponent.history[-2] == D)) + j1
        return D if self.table[e] == 1 else C


def check_prompt(models: str, tag: str) -> tuple[int, int]:
    """The stored user messages of the original collection must equal user_prompt() on the same histories."""
    m = np.load(os.path.join(models, tag, "matches.npz"), allow_pickle=True)
    names = [str(x) for x in m["opp"]]
    a, b = m["llm_defect"][names.index("Defector")], m["opp_defect"][names.index("Defector")]

    def actions(x, t):
        return [D if v else C for v in x[:t]]

    want = {user_prompt(actions(a, t), actions(b, t), t)[-160:] for t in (0, 1, 5, 50, 199)}
    seen = set()
    with open(os.path.join(models, tag, "raw.jsonl")) as f:
        for line in f:
            u = json.loads(line)["user"]
            if u in want:
                seen.add(u)
            if seen == want:
                break
    return len(seen), len(want)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["replay", "tables", "pair"])
    p.add_argument("--tag_a", required=True)
    p.add_argument("--model_a", required=True)
    p.add_argument("--tag_b", default="")
    p.add_argument("--model_b", default="")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--models", default="results/llm_ipd", help="recorded matches and raw requests")
    p.add_argument("--predictions", default="results/ipd/llm_predictions.npz")
    a = p.parse_args()
    if a.mode == "pair" and not (a.tag_b and a.model_b):
        p.error("--mode pair needs --tag_b and --model_b")
    return a


def main() -> None:
    a = parse_args()
    ta, tb = a.tag_a, a.tag_b if a.mode == "pair" else ""
    out = os.path.join(a.models, "live", f"{a.mode}_{ta}" + (f"_vs_{tb}" if tb else ""))
    os.makedirs(out, exist_ok=True)
    for t in {ta, tb} - {""}:
        got, want = check_prompt(a.models, t)
        print(f"prompt check {t}: {got}/{want} stored user messages reproduced", flush=True)
        if got != want:
            sys.exit(f"prompt mismatch for {t}; nothing played")
    A = LanguageModel(a.model_a, os.path.join(out, f"raw_{ta}.jsonl"), name=ta)
    jobs = []
    if a.mode == "replay":
        by_name = {s.name: s for s in axl.strategies}
        for name in PROBES:
            opp = (lambda: axl.Random(0.5)) if name == "Random" else by_name[name]
            jobs.append((name, 0, lambda opp=opp: (A.player(), opp())))
    elif a.mode == "tables":
        E = np.load(a.predictions, allow_pickle=True)
        for q in range(int(E[f"deploy_{ta}_n"])):
            tab, nm = E[f"deploy_{ta}_{q}_table"], int(E[f"deploy_{ta}_{q}_n_mem"])
            for r in range(a.reps):
                jobs.append((f"w{q}_m{nm}", r, lambda tab=tab, nm=nm, q=q: (A.player(), MemoryTable(tab, nm, f"w{q}"))))
    else:
        base_b = os.environ.get("LLM_BASE_URL_B") or os.environ.get("LLM_BASE_URL")
        B = A if tb == ta else LanguageModel(a.model_b, os.path.join(out, f"raw_{tb}.jsonl"), base_url=base_b, name=tb)
        for r in range(a.reps):
            jobs.append((tb, r, lambda: (A.player(), B.player())))
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(lambda f=f, r=r: play_match(*f(), TURNS, r)): (n, r) for n, r, f in jobs}
        for fu in as_completed(futs):
            n, r = futs[fu]
            x, y, s0, s1 = fu.result()
            rows.append((n, r, x, y, s0, s1))
            print(
                f"  {a.mode} {ta} vs {n} rep{r}: {s0:.3f} / {s1:.3f}  coop {1 - x.mean():.2f}/{1 - y.mean():.2f}  "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    rows.sort(key=lambda row: (row[0], row[1]))
    extra = {}
    if a.mode == "replay":
        M = np.load(os.path.join(a.models, ta, "matches.npz"), allow_pickle=True)
        names = [str(x) for x in M["opp"]]
        agree, first = {}, {}
        for n, _, x, *_ in rows:
            rec = M["llm_defect"][names.index(n)]
            agree[n] = float((x == rec).mean())
            first[n] = int(np.argmax(x != rec)) if (x != rec).any() else TURNS
            print(
                f"  replay {ta} vs {n}: move agreement {agree[n]:.3f}, first divergence at round {first[n]}", flush=True
            )
        extra = dict(agree=np.array([agree[n] for n, *_ in rows]), first_div=np.array([first[n] for n, *_ in rows]))
    np.savez(
        os.path.join(out, "matches.npz"),
        mode=a.mode,
        tag_a=ta,
        tag_b=tb,
        opp=np.array([x[0] for x in rows]),
        rep=np.array([x[1] for x in rows]),
        a_defect=np.stack([x[2] for x in rows]),
        b_defect=np.stack([x[3] for x in rows]),
        a_score=np.array([x[4] for x in rows]),
        b_score=np.array([x[5] for x in rows]),
        calls_a=A.calls,
        fail_a=A.fail,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    )
    print(f"saved {out}/matches.npz  calls {A.calls} unparseable {A.fail}", flush=True)


if __name__ == "__main__":
    main()
