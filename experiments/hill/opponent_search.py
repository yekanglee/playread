"""Opponent search through an inferred policy (Figure 4a, Figure 6).

For each held-out strategy, from its record alone (k episodes): read a policy, search the scripted family
for the opponent that beats that policy most (`playread.search.opponent.search`), then play the opponent
against the original strategy. Scoring is hard play under the condition being evaluated.

Every method gets the same number of matches against its target for choosing (the budget). Verification
is separate: fresh start positions, the same for the inferred policy (predicted margin) and the original
(realized margin).

    search    the search against the inferred policy
    pick      the best of the pool opponents by the inferred policy's margins, budget / n_pool starts each
    random    the first n_random candidates of the random stage, without selection
    oracle    the same search against the original (an upper bound that spends real matches)
    pick*     the best pool opponent by the original's margins

The oracle and pick* do not depend on the reader; they are cached in a file named by the settings.
Readers: PlayRead, the attentive neural process, behavioral cloning (fitted for all strategies at once),
the context-window reader and Prompt-DT. Record subsets follow the main table.

    python experiments/hill/opponent_search.py --reader playread
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from playread.baselines.neural_process import ANP, anp_context
from playread.data.hill import build_hill_data, sample_record
from playread.evaluation.metrics import _rank
from playread.evaluation.results import condition_label
from playread.games.hill import make_env
from playread.models.context_window import ContextWindowReader
from playread.models.playread import PlayRead
from playread.models.prompt_dt import PromptDT
from playread.search.opponent import SearchConfig, params_tensor, play_candidates, sample_candidates, search, to_params
from playread.search.targets import (
    ANPTargets,
    BCTargets,
    ContextWindowTargets,
    PlayReadTargets,
    PromptDTTargets,
    ScriptedTargets,
    fit_bc_batched,
)
from playread.training.memory_tuning import context_window_prompt
from playread.utils import setup

READERS = ("playread", "anp", "bc", "context_window", "prompt_dt")
CHECKPOINTS = {
    "playread": "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts0.ckpt",
    "anp": "checkpoints/hill/anp_d256x2_x4500_ts0.ckpt",  # as published, the ANP row of Table 1
    "context_window": "checkpoints/hill/context_window_d128_l6_x4500_ep300_dag2b0.5_ts0.ckpt",
    "prompt_dt": "checkpoints/hill/prompt_mt_bc_d128_l6_x4500_ep300_ts0.ckpt",
}
PROMPT_SEED = 4242  # prompt segments of budget k are drawn from PROMPT_SEED + k, as in the main table
ANP_CONTEXT_SEED = 123


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reader", required=True, choices=READERS)
    p.add_argument("--checkpoint", default="", help="default: the reader's entry in CHECKPOINTS")
    p.add_argument("--seed", type=int, default=0, help="population, records and split")
    p.add_argument("--n_test", type=int, default=200, help="the first n held-out strategies")
    p.add_argument("--budgets", default="1,6,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--subset_seed", type=int, default=7)
    reader = p.add_argument_group("readers")
    reader.add_argument("--deterministic", action="store_true", help="inferred policies play their mean action")
    reader.add_argument("--keys", default="flat")
    reader.add_argument("--window", type=int, default=1)
    reader.add_argument("--d", type=int, default=128)
    reader.add_argument("--layers", type=int, default=4)
    reader.add_argument("--anp_d", type=int, default=256)
    reader.add_argument("--anp_layers", type=int, default=2)
    reader.add_argument("--anp_points", type=int, default=1024)
    reader.add_argument("--bc_steps", type=int, default=1000)
    reader.add_argument("--bc_weight_decay", type=float, default=0.1)
    s = p.add_argument_group("search")
    defaults = SearchConfig()
    for field, value in asdict(defaults).items():
        s.add_argument(f"--{field}", type=type(value), default=value)
    s.add_argument("--population_share", type=float, default=0.5)
    s.add_argument("--search_seed", type=int, default=0)
    v = p.add_argument_group("verification and references")
    v.add_argument("--n_verify", type=int, default=64)
    v.add_argument("--n_random", type=int, default=16)
    v.add_argument("--pick_starts", type=int, default=-1, help="starts per pool opponent (-1: budget / n_pool)")
    v.add_argument("--no_oracle", action="store_true")
    io = p.add_argument_group("io")
    io.add_argument("--chunk", type=int, default=4096, help="matches per batch against an inferred policy")
    io.add_argument("--chunk_scripted", type=int, default=32768, help="matches per batch against the originals")
    io.add_argument("--out", default="", help="default: results/hill/opponent_search_<reader>.pt")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def save(obj, path: str) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def spearman_1d(a, b) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if len(a) <= 3 or a.std() <= 1e-12 or b.std() <= 1e-12:
        return float("nan")
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def main() -> None:
    a = parse_args()
    log = setup().info
    dev = a.device

    def now() -> float:
        if str(dev).startswith("cuda"):
            torch.cuda.synchronize()
        return time.time()

    data = build_hill_data(seed=a.seed, n_test=a.n_test, device=dev)
    nt = len(data.test_rows)
    rows = list(range(nt))
    config = SearchConfig(**{f: getattr(a, f) for f in asdict(SearchConfig())})
    budget = config.budget
    pick_starts = a.pick_starts if a.pick_starts > 0 else max(1, budget // len(data.pool))
    settings = dict(
        asdict(config),
        n_test=nt,
        seed=a.seed,
        n_pool=len(data.pool),
        population_share=a.population_share,
        search_seed=a.search_seed,
        n_verify=a.n_verify,
        n_random=a.n_random,
        pick_starts=pick_starts,
    )
    signature = hashlib.md5(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    out_path = a.out or f"results/hill/opponent_search_{a.reader}.pt"
    oracle_path = os.path.join(os.path.dirname(out_path) or ".", f"opponent_search_oracle_{signature}.pt")
    reader_settings = dict(
        reader=a.reader,
        checkpoint=a.checkpoint or CHECKPOINTS.get(a.reader, ""),
        deterministic=a.deterministic,
        bc_steps=a.bc_steps,
        bc_weight_decay=a.bc_weight_decay,
        subset_seed=a.subset_seed,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if os.path.exists(out_path):
        res = torch.load(out_path, weights_only=False)
        if res["settings"] != settings or res["reader_settings"] != reader_settings:
            raise SystemExit(f"{out_path} was made with other settings; pass another --out")
    else:
        res = dict(
            settings=settings,
            reader_settings=reader_settings,
            test_ids=list(data.test),
            families=data.test_families,
            oracle={},
            runs={},
        )
    oracle = torch.load(oracle_path, weights_only=False) if os.path.exists(oracle_path) else {}
    log(
        f"opponent search, reader {a.reader}: {nt} strategies, budget {budget} matches per strategy "
        f"(pick: {pick_starts} starts x {len(data.pool)} pool opponents)"
    )

    original = ScriptedTargets([data.population[i]["params"] for i in data.test], dev, chunk=a.chunk_scripted)
    u0 = sample_candidates(nt, config.n_candidates, a.population_share, seed=12345 + a.search_seed)
    x_pool = params_tensor([data.population[i]["params"] for i in data.pool])[None].expand(nt, -1, -1).contiguous()

    def search_seed(c: int) -> int:
        return 1000 * c + 17 + 100000 * a.search_seed

    def verify_seed(c: int) -> int:
        return 777000 + c

    def pool_seed(c: int) -> int:
        return 2000 * c + 3

    def run_oracle(c: int) -> dict:
        if c in oracle:
            return oracle[c]
        env = make_env(c, device=dev)
        t0 = now()
        o = search(env, original, rows, u0, config, search_seed(c), log=log)
        o["real"] = play_candidates(env, original, rows, o["params"][:, None], a.n_verify, verify_seed(c))[:, 0]
        t1 = now()
        pool_true = play_candidates(env, original, rows, x_pool, pick_starts, pool_seed(c))
        o["bench_true"] = pool_true
        o["bench_pick"] = pool_true.argmax(1)
        best = x_pool[torch.arange(nt), o["bench_pick"]][:, None]
        o["bench_real"] = play_candidates(env, original, rows, best, a.n_verify, verify_seed(c))[:, 0]
        o["seconds"] = dict(search=t1 - t0, bench=now() - t1)
        log(
            f"oracle @c{c}: search {o['seconds']['search']:.0f}s, realized {float(o['real'].mean()):+.3f}; "
            f"pool oracle realized {float(o['bench_real'].mean()):+.3f}"
        )
        oracle[c] = o
        fresh = torch.load(oracle_path, weights_only=False) if os.path.exists(oracle_path) else {}
        fresh[c] = o
        save(fresh, oracle_path)
        return o

    def load_model(model: torch.nn.Module) -> torch.nn.Module:
        path = reader_settings["checkpoint"]
        model.load_state_dict(torch.load(path, map_location=dev))
        model.eval()
        model.requires_grad_(False)
        return model

    def make_targets(k: int):
        rec = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
        t0 = now()
        if a.reader == "playread":
            model = load_model(PlayRead(keys=a.keys, window=a.window, d=a.d, dk=a.d // 2, layers=a.layers).to(dev))
            with torch.no_grad():
                memory = model.memory(*(rec[x].to(dev) for x in ("state", "action", "opp_action")))
            targets = PlayReadTargets(model, memory, deterministic=a.deterministic, chunk=a.chunk)
        elif a.reader == "anp":
            model = load_model(ANP(a.anp_d, a.anp_layers).to(dev))
            context = anp_context(
                model, rec["state"], rec["action"], a.anp_points, seed=ANP_CONTEXT_SEED + k, device=dev
            )
            targets = ANPTargets(model, context, chunk=a.chunk)
        elif a.reader == "context_window":
            model = load_model(ContextWindowReader(d=128, layers=6, heads=4, max_steps=1024).to(dev))
            cache = context_window_prompt(model, rec, dev, PROMPT_SEED + k)
            targets = ContextWindowTargets(model, cache, deterministic=a.deterministic, chunk=a.chunk)
        elif a.reader == "prompt_dt":
            model = load_model(PromptDT(d=128, layers=6, heads=4, max_steps=1024, K=20, use_rtg=False).to(dev))
            cache = context_window_prompt(model, rec, dev, PROMPT_SEED + k)
            with torch.no_grad():
                target = torch.cat([model.target_return(rec["state"][c0 : c0 + 50].to(dev)) for c0 in range(0, nt, 50)])
            targets = PromptDTTargets(model, cache, target, chunk=a.chunk)
        else:
            weights = fit_bc_batched(
                rec["state"], rec["action"], steps=a.bc_steps, weight_decay=a.bc_weight_decay, device=dev
            )
            targets = BCTargets(weights, chunk=max(a.chunk, 16384))
        log(f"{a.reader} read of {nt} strategies from {k} episodes: {now() - t0:.1f}s")
        return targets, now() - t0

    def row(name: str, pred, real, oracle_real) -> str:
        pred, real = np.asarray(pred, float), np.asarray(real, float)
        gap = "    -"
        if oracle_real is not None:
            gap = f"{float(np.mean(np.asarray(oracle_real, float)[:, None] - real.reshape(len(oracle_real), -1))):+.3f}"
        return (
            f"    {name:<16} {real.mean():+.3f}  {(real > 0).mean():.2f}  {pred.mean():+.3f}  "
            f"{np.abs(pred - real).mean():.3f}  {spearman_1d(pred, real):+.2f}  {gap}"
        )

    def table(k: int, c: int) -> None:
        r, o = res["runs"][f"k{k}_c{c}"], res["oracle"].get(c)
        oracle_real = None if o is None else o["real"].numpy()
        sec = r["seconds"]
        lines = [
            f"  {a.reader} k={k} c{c} ({condition_label(c)}), {nt} strategies, budget {budget}; "
            f"read {sec['read']:.0f}s search {sec['search']:.0f}s pick {sec['pick']:.0f}s verify {sec['verify']:.0f}s",
            "    method           realized wins  predicted MAE   rho    oracle-gap",
            row("search", r["write"]["pred"], r["write"]["real"], oracle_real),
            row("pick from pool", r["pick"]["pred"], r["pick"]["real"], oracle_real),
            row(f"random (x{a.n_random})", r["random"]["pred"], r["random"]["real"], oracle_real),
        ]
        if o is not None:
            picked_true = o["bench_true"][torch.arange(nt), o["bench_pick"]]
            lines += [
                row("oracle search", o["score"], o["real"], oracle_real) + "   (predicted = its shortlist score)",
                row("pick* (true)", picked_true, o["bench_real"], oracle_real),
            ]
            wr = r["write"]["real"].numpy()
            rank = ""
            if "true_rank" in r["pick"]:
                median = float(np.median(r["pick"]["true_rank"]))
                rank = f"true rank of the policy's pool pick: median {median:.0f} of {len(data.pool)}"
            lines.append(
                f"    search >= oracle - 0.05 for {(wr >= oracle_real - 0.05).mean():.2f} of strategies; {rank}"
            )
        log("\n" + "\n".join(lines))

    cached = {}
    for k in map(int, a.budgets.split(",")):
        for c in map(int, a.conditions.split(",")):
            key = f"k{k}_c{c}"
            if not a.no_oracle and c not in res["oracle"]:
                res["oracle"][c] = run_oracle(c)
                save(res, out_path)
            if key in res["runs"]:
                table(k, c)
                continue
            if k not in cached:
                cached = {k: make_targets(k)}
            targets, t_read = cached[k]
            env = make_env(c, device=dev)
            t0 = now()
            log(f"search through {a.reader} k={k} @c{c}")
            w = search(env, targets, rows, u0, config, search_seed(c), log=log)
            t1 = now()
            pick_all = play_candidates(env, targets, rows, x_pool, pick_starts, pool_seed(c))
            pick = pick_all.argmax(1)
            t2 = now()
            x_eval = torch.cat(
                [w["params"][:, None], x_pool[torch.arange(nt), pick][:, None], to_params(u0[:, : a.n_random])], 1
            )
            pred = play_candidates(env, targets, rows, x_eval, a.n_verify, verify_seed(c))
            real = play_candidates(env, original, rows, x_eval, a.n_verify, verify_seed(c))
            t3 = now()
            entry = dict(
                write=dict(w, pred=pred[:, 0], real=real[:, 0]),
                pick=dict(idx=pick, pred_all=pick_all, pred=pred[:, 1], real=real[:, 1]),
                random=dict(params=x_eval[:, 2:], pred=pred[:, 2:], real=real[:, 2:]),
                evals=dict(search=budget, pick=pick_starts * len(data.pool), verify=a.n_verify),
                seconds=dict(read=t_read, search=t1 - t0, pick=t2 - t1, verify=t3 - t2),
            )
            if c in res["oracle"]:  # rank of the policy's pick by the original's margins (0 = best)
                bt = res["oracle"][c]["bench_true"]
                entry["pick"]["true_rank"] = (bt > bt[torch.arange(nt), pick][:, None]).sum(1)
            res["runs"][key] = entry
            save(res, out_path)
            table(k, c)
    if str(dev).startswith("cuda"):
        log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    log(f"done -> {out_path}")


if __name__ == "__main__":
    main()
