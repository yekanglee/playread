"""Read the PPO test agents with every method, zero-shot. Table 11 and the PPO cells of Tables 2 and 6.

No reader is retrained: each reads an agent's probe record and plays the agent against the evaluation
pool exactly as for the scripted test strategies (same budgets, record subsets, estimator and starts).
Every method gets identical record tensors, logged by hash. Methods:

    ceiling          the true agents through the same estimator
    playread, cnp, anp, set_encoder, context_window, prompt_dt
                     population-trained readers, seeds of rl.readers.SEEDS unless --seeds
    bc               behavioral cloning per agent, with the steps and weight decay chosen in train_bc.py
    embed            an embedding with a pairwise readout, retrained on the scripted population
    blade_chest      Blade-Chest with 40% of each agent's results under the standard condition

    python experiments/hill/rl_evaluate.py --methods ceiling,playread,cnp,anp,set_encoder,bc,embed,blade_chest
    python experiments/hill/rl_evaluate.py --methods playread --budgets 1 --stride 1 --tune_steps 100 --tune_block 20
    python experiments/hill/rl_evaluate.py --methods playread --budgets 18 --tune_steps 3000
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import torch

from playread.baselines.bc import fit_bc
from playread.baselines.embedding import encode_all, train_encoder, train_readout
from playread.data.hill import build_hill_data, sample_record
from playread.evaluation.metrics import bootstrap_ci
from playread.evaluation.results import ResultStore
from playread.evaluation.rollout import payoff_rows, payoff_table
from playread.games.hill import STANDARD_CONDITION
from playread.rl.agents import load_agents
from playread.rl.outcomes import blade_chest_new_rows, label_mask, readout_table
from playread.rl.ppo import AgentPolicy
from playread.rl.protocol import matchup_table
from playread.rl.readers import READERS, SEEDS, default_checkpoint, load_reader, read_record, reader_player, record_hash
from playread.training.memory_tuning import tune_context_window, tune_memory
from playread.utils import setup

# Readers whose weights were frozen when the published numbers were scored (see rl.readers.load_reader).
FROZEN = ("cnp", "context_window", "prompt_dt")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", default="ceiling,playread,cnp,anp,set_encoder,bc,embed,blade_chest")
    p.add_argument("--agents", default="results/hill/rl_test", help="directory of the test agents (rl_agents.py)")
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--n_extra", type=int, default=4500)
    ev = p.add_argument_group("evaluation")
    ev.add_argument("--budgets", default="1,6,18")
    ev.add_argument("--conditions", default="4,8")
    ev.add_argument("--n_starts", type=int, default=8)
    ev.add_argument("--subset_seed", type=int, default=7)
    ev.add_argument("--swap_records", action="store_true", help="read every agent with another agent's record")
    rd = p.add_argument_group("readers")
    rd.add_argument("--checkpoint", action="append", default=[], metavar="KIND=PATTERN",
                    help="checkpoint pattern of a reader, {seed} for the training seed")  # fmt: skip
    rd.add_argument("--seeds", default="", help="training seeds of every reader (default rl.readers.SEEDS)")
    rd.add_argument("--tag", default="", help="name suffix of the reader rows, e.g. -noII or -expanded")
    rd.add_argument("--variant", default="", choices=["", "no_retrieval", "no_live_history", "no_future"])
    rd.add_argument("--stride", type=int, default=5, help="PlayRead's steps between memory moments")
    rd.add_argument("--tune_steps", type=int, default=0, help="tune PlayRead's memory on the record (0: no)")
    rd.add_argument("--tune_lr", type=float, default=0.01)
    rd.add_argument("--tune_keys", action="store_true")
    rd.add_argument("--tune_block", type=int, default=0, help="hide blocks of steps instead of episodes")
    rd.add_argument("--trust_region", type=float, default=0.0)
    rd.add_argument("--deterministic", action="store_true", help="the tuned PlayRead plays its mean action")
    rd.add_argument("--cw_tune_steps", type=int, default=0, help="the same tuning of the context-window prompt")
    rd.add_argument("--cw_tune_lr", type=float, default=0.01)
    rd.add_argument("--cw_tune_keys", action="store_true")
    rd.add_argument("--cw_tune_block", type=int, default=0)
    rd.add_argument("--cw_no_history", action="store_true", help="context-window reader without live history")
    rd.add_argument("--pdt_returns", action="store_true", help="Prompt-DT with return-to-go tokens")
    ob = p.add_argument_group("outcome baselines")
    ob.add_argument("--bc_choice", default="results/hill/bc_seed0.pt", help="results of train_bc.py")
    ob.add_argument(
        "--labels",
        default="results/hill/labels_x4500_seed0_M2.pt",
        help="margins of every training strategy against the 500 original ones, standard condition",
    )
    p.add_argument("--out", default="results/hill/rl_evaluate.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def reader_tag(kind: str, a: argparse.Namespace) -> str:
    tag = kind
    if kind == "playread":
        tag += f"-{a.variant}" if a.variant else ""
        tag += f"-s{a.stride}" if a.stride != 5 else ""
        if a.tune_steps:
            tag += f"-mt{a.tune_steps}" + ("kv" if a.tune_keys else "")
            tag += f"lr{a.tune_lr}" if a.tune_lr != 0.01 else ""
            tag += (f"b{a.tune_block}" if a.tune_block else "") + (f"tr{a.trust_region}" if a.trust_region else "")
            tag += "det" if a.deterministic else ""
    if kind == "context_window":
        tag += "-nohist" if a.cw_no_history else ""
        if a.cw_tune_steps:
            tag += f"-mt{a.cw_tune_steps}" + ("kv" if a.cw_tune_keys else "")
            tag += f"lr{a.cw_tune_lr}" if a.cw_tune_lr != 0.01 else ""
            tag += f"b{a.cw_tune_block}" if a.cw_tune_block else ""
    if kind == "prompt_dt" and a.pdt_returns:
        tag += "-rtg"
    return tag + ("-swap" if a.swap_records else "") + a.tag


def summarize(store: ResultStore, recipes, budgets, conditions, log) -> None:
    """Mean over seeds, sd over seeds and a bootstrap interval over agents of the seed-averaged Spearman,
    per method, budget and condition; then per recipe."""
    stems: dict[str, list[str]] = {}
    for name in store.results:
        if isinstance(name, str) and "@" in name:
            stems.setdefault(re.sub(r"_ts\d+", "", name), []).append(name)
    kinds = np.array([r.kind for r in recipes])
    for stem, names in stems.items():
        for c in conditions:
            rows = [store.results[n][c]["spearman"] for n in names if c in store.results[n]]
            if not rows:
                continue
            seeds = [float(np.nanmean(r)) for r in rows]
            per_agent = np.nanmean(np.stack(rows), 0)
            _, (lo, hi) = bootstrap_ci(per_agent)
            by_recipe = "  ".join(f"{k} {np.nanmean(per_agent[kinds == k]):.3f}" for k in dict.fromkeys(kinds))
            log.info(f"{stem:>34} @c{c}: {np.mean(seeds):.3f} +-{np.std(seeds):.3f} [{lo:.3f},{hi:.3f}] "
                     f"({len(rows)} seeds) | {by_recipe}")  # fmt: skip


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    dev = a.device
    methods = a.methods.split(",")
    budgets = [int(x) for x in a.budgets.split(",")]
    conditions = [int(x) for x in a.conditions.split(",")]
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    pool = [data.population[i]["params"] for i in data.pool]
    bank, recipes, _ = load_agents(f"{a.agents}/agents.pt", dev)
    records = torch.load(f"{a.agents}/records.pt", weights_only=False)
    truth = torch.load(f"{a.agents}/truth32.pt", weights_only=False)["truth"]
    n = len(recipes)
    store = ResultStore(a.out, truth, np.array([r.kind for r in recipes]), log.info)
    M = a.n_starts

    subs = {k: sample_record(records, list(range(n)), k, a.subset_seed + k) for k in budgets}
    if a.swap_records:  # agent i reads the record of agent (i + 1 + n // 3) mod n
        perm = (torch.arange(n) + 1 + n // 3) % n
        subs = {k: {key: v[perm] for key, v in sub.items()} for k, sub in subs.items()}
    hashes = {k: record_hash(sub) for k, sub in subs.items()}
    for k, h in hashes.items():
        log.info("k=%d: record tensors %s, sha256 %s", k, tuple(subs[k]["state"].shape), h)
    store.results["record_hashes"] = hashes

    def agents(rows) -> AgentPolicy:
        return AgentPolicy(bank, torch.tensor(rows, device=dev))

    if "ceiling" in methods:
        for c in conditions:
            if not store.has("ceiling", c):
                torch.manual_seed(1500 + c)
                pred = payoff_table(lambda: AgentPolicy(bank, torch.arange(n, device=dev).repeat(M)), n, pool, c, M,
                                    device=dev)  # fmt: skip
                store.add("ceiling", c, pred, bias=float((pred - truth[c]).mean()))

    patterns = {kind: default_checkpoint(kind, a.variant) for kind in READERS}
    patterns.update(x.split("=", 1) for x in a.checkpoint)
    for kind in [m for m in methods if m in READERS]:
        tag = reader_tag(kind, a)
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else SEEDS[kind]
        base = 4000 if kind == "playread" else 5000
        for ts in seeds:
            name = f"{tag}_ts{ts}"
            if all(store.has(f"{name}@k{k}", c) for k in budgets for c in conditions):
                continue
            path = patterns[kind].format(seed=ts)
            build_kw = {"playread": dict(variant=a.variant, stride=a.stride),
                        "context_window": dict(live_history=not a.cw_no_history),
                        "prompt_dt": dict(returns=a.pdt_returns)}.get(kind, {})  # fmt: skip
            model = load_reader(kind, path, dev, frozen=kind in FROZEN, **build_kw)
            log.info("%s: %s", name, path)
            for k in budgets:
                sub = subs[k]
                assert record_hash(sub) == hashes[k]
                read = None
                for c in conditions:
                    if store.has(f"{name}@k{k}", c):
                        continue
                    torch.manual_seed(base + 100 * ts + 10 * k + c)
                    if read is None:  # tuned once per record, after the first condition's seed, then reused
                        read = prepare_read(kind, model, sub, k, a, dev, log)
                    deterministic = a.deterministic and a.tune_steps > 0 and kind == "playread"
                    make_player = reader_player(kind, model, read, M, deterministic)
                    with torch.no_grad():
                        store.add(f"{name}@k{k}", c, payoff_table(make_player, n, pool, c, M, device=dev))
            del model

    if "bc" in methods:
        choice = torch.load(a.bc_choice, weights_only=False)
        for k in budgets:
            key = f"bc@k{k}"
            if all(store.has(key, c) for c in conditions):
                continue
            cell = next(v for c, v in choice[f"bc-fair@k{k}"].items() if isinstance(c, int))
            players = [fit_bc(subs[k]["state"][i], subs[k]["action"][i], steps=cell["steps"], weight_decay=cell["wd"],
                              device=dev) for i in range(n)]  # fmt: skip
            log.info("bc k=%d: %d policies, steps %d, weight decay %s", k, n, cell["steps"], cell["wd"])
            for c in conditions:
                if not store.has(key, c):
                    torch.manual_seed(6000 + 10 * k + c)
                    store.add(key, c, payoff_rows(players, pool, c, M, device=dev), steps=cell["steps"], wd=cell["wd"])

    if {"embed", "blade_chest"} & set(methods):
        labels = torch.load(a.labels)
        mask = label_mask(labels)
    if "embed" in methods and not all(store.has(f"embed@k{k}", c) for k in budgets for c in conditions):
        encoder = train_encoder(data.records, data.train_rows, epochs=60, device=dev, log=log.info)
        train_rec = {key: data.records[key][data.train_rows] for key in ("state", "action", "opp_action")}
        embeddings = encode_all(encoder, train_rec, dev)
        readout = train_readout(embeddings, labels, mask, device=dev, log=log.info)
        for k in budgets:
            pred = readout_table(readout, encode_all(encoder, subs[k], dev), embeddings[: len(pool)])
            for c in conditions:
                store.add(f"embed@k{k}", c, pred)
    if "blade_chest" in methods and not all(store.has("blade_chest", c) for c in conditions):
        torch.manual_seed(77)
        observed = matchup_table(agents, n, pool, STANDARD_CONDITION, 2, seed=a.seed + 77, device=dev)
        pred = blade_chest_new_rows(labels, mask, observed, device=dev)
        for c in conditions:
            store.add("blade_chest", c, pred)

    summarize(store, recipes, budgets, conditions, log)
    torch.save(store.results, store.path)
    log.info("done")


def prepare_read(kind, model, sub, k, a, dev, log):
    """What a reader plays from: the plain read, or the tuned memory or prompt."""
    if kind == "playread" and a.tune_steps > 0:
        key_parts, values, secs = tune_memory(model, sub, a.tune_steps, a.tune_lr, dev, seed=0, tune_keys=a.tune_keys,
                                              block=a.tune_block, trust_region=a.trust_region)  # fmt: skip
        log.info("   memory tuned on the record: %d steps, lr %s, %.0fs", a.tune_steps, a.tune_lr, secs)
        return key_parts, values
    if kind == "context_window" and a.cw_tune_steps > 0:
        cache, secs = tune_context_window(model, sub, a.cw_tune_steps, a.cw_tune_lr, dev, 4242 + k, seed=0,
                                          tune_keys=a.cw_tune_keys, block=a.cw_tune_block)  # fmt: skip
        log.info("   prompt tuned on the record: %d steps, lr %s, block %d, %.0fs", a.cw_tune_steps, a.cw_tune_lr,
                 a.cw_tune_block, secs)  # fmt: skip
        return cache
    return read_record(kind, model, sub, k, dev)


if __name__ == "__main__":
    main()
