"""Readers under changed physics of the hill game (appendix on changes of dynamics and rules).

A held-out strategy is read from its record of the original physics, and its inferred policy then plays
the pool under a changed rule (games.hill.CHANGED_RULES):

    speed       the speed cap at 0.3 instead of 1.0
    force       every action capped at half the force
    step        an integration step of 0.15 instead of 0.1
    standard    the original physics

The truth is the original strategies played under the same rule, 32 starts per matchup. It is computed
once per rule and saved; it is played under a forked random stream, so the matches that follow are the
same whether the truth was computed or loaded.

Methods (--methods), all reading the same records:

    playread, context_window, anp, cnp, set_encoder, prompt_dt
        readers trained on the original physics
    playread_rules, context_window_rules, anp_rules, cnp_rules, set_encoder_rules
        the same readers trained under random physics with the physical parameters as inputs
        (--random_rules --observe_rules); their states carry the parameters of the rule in play
    bc  behavioral cloning per strategy, at the steps and weight decay train_bc.py chose; it has no
        population, so it gets no rule input

Readers that observe the rules and readers that do not need records of different width, so one run takes
methods of one kind only. Readers play without memory tuning. Scripted opponents draw their action noise
from the global random stream, so a method's matches depend on the methods played before it in the same
run. The published upper block ran PlayRead with the ANP reader, and each other reader in a run of its
own:

    python experiments/hill/rule_change.py --rule force --methods playread_rules,anp_rules
    python experiments/hill/rule_change.py --rule force --methods cnp_rules --out results/hill/rule_change_force_C.json
    python experiments/hill/rule_change.py --rule force --methods bc --out results/hill/rule_change_force_D.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from playread.baselines.bc import fit_bc
from playread.baselines.neural_process import ANP, CNP
from playread.baselines.set_encoder import SetEncoderReader
from playread.data.hill import HillData, build_hill_data, matchups, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.rollout import payoff_rows, payoff_table
from playread.games.hill import CHANGED_RULES, RULE_FEATURES, STANDARD_CONDITION, STATE_FEATURES, HillRules
from playread.models.context_window import ContextWindowReader
from playread.models.playread import PlayRead
from playread.rl.readers import CHECKPOINTS, load_reader, read_record, reader_player
from playread.utils import setup

RULE_SUFFIX = "_rules"
RULE_CHECKPOINTS = {
    "playread": "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_rulernd_ruleobs_ts{seed}.ckpt",
    "context_window": "checkpoints/hill/context_window_d128_l6_x4500_ep300_dag2b0.5_rulernd_ruleobs_ts{seed}.ckpt",
    "anp": "checkpoints/hill/anp_d256x2_x4500_dag_rulernd_ruleobs_ts{seed}.ckpt",
    "cnp": "checkpoints/hill/cnp_d512x3_x4500_dag_rulernd_ruleobs_ts{seed}.ckpt",
    "set_encoder": "checkpoints/hill/set_encoder_d256x2_x4500_dag_rulernd_ruleobs_ts{seed}.ckpt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule", default="force", choices=list(CHANGED_RULES))
    p.add_argument("--methods", default="playread_rules,anp_rules")
    p.add_argument("--budgets", default="18,1")
    p.add_argument("--seeds", default="0,1,2", help="training seeds")
    p.add_argument("--seed", type=int, default=0, help="population, records and truth")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--truth_starts", type=int, default=32)
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument(
        "--checkpoint", action="append", default=[], metavar="METHOD=TEMPLATE",
        help="checkpoint of a method, {seed} is the training seed (repeatable)",
    )  # fmt: skip
    p.add_argument("--bc_choice", default="results/hill/bc_seed0.pt", help="train_bc.py results with its choices")
    p.add_argument("--truth", default="", help="default results/hill/rule_truth_<rule>_M<truth_starts>.pt")
    p.add_argument("--out", default="", help="default results/hill/rule_change_<rule>.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def observes_rules(method: str) -> bool:
    return method.endswith(RULE_SUFFIX)


def build_observing_reader(kind: str) -> nn.Module:
    """A reader of the published size whose states carry the physical parameters."""
    state_dim = len(STATE_FEATURES) + len(RULE_FEATURES)
    if kind == "playread":
        return PlayRead(
            keys="flat", window=1, stride=5, value_future=True, d=128, dk=64, layers=4, own_actions=True,
            retrieval=True, live_history=True, state_dim=state_dim,
        )  # fmt: skip
    if kind == "context_window":
        return ContextWindowReader(d=128, layers=6, heads=4, max_steps=1024, state_dim=state_dim)
    if kind == "anp":
        return ANP(256, 2, state_dim=state_dim)
    if kind == "cnp":
        return CNP(512, 3, state_dim)
    if kind == "set_encoder":
        return SetEncoderReader(256, 2, state_dim=state_dim)
    raise ValueError(f"no rule-observing reader {kind!r}")


def load_method(method: str, path: str, device: str) -> nn.Module:
    """A trained reader in eval mode with its weights frozen."""
    if not observes_rules(method):
        return load_reader(method, path, device)
    model = build_observing_reader(method.removesuffix(RULE_SUFFIX)).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    model.requires_grad_(False)
    return model


def play_method(
    method: str, model: nn.Module, record: dict, k: int, opponents: list, rules: HillRules, n_starts: int, device: str
) -> torch.Tensor:
    """Predicted margins [n, len(opponents)] of the strategies of `record`, played under `rules`."""
    kind = method.removesuffix(RULE_SUFFIX)
    make_player = reader_player(kind, model, read_record(kind, model, record, k, device), n_starts)
    with torch.no_grad():
        return payoff_table(make_player, record["state"].shape[0], opponents, STANDARD_CONDITION, n_starts,
                            rules=rules, observe_rules=observes_rules(method), device=device)  # fmt: skip


def play_bc(
    record: dict,
    opponents: list,
    rules: HillRules,
    steps: int,
    wd: float,
    seed: int,
    k: int,
    n_starts: int,
    device: str,
) -> torch.Tensor:
    """Behavioral cloning of every strategy of `record`, played under `rules` [n, len(opponents)]."""
    players = [fit_bc(record["state"][i], record["action"][i], steps=steps, weight_decay=wd, seed=seed, device=device)
               for i in range(record["state"].shape[0])]  # fmt: skip
    return payoff_rows(players, opponents, STANDARD_CONDITION, n_starts, rules=rules, device=device,
                       seed=2000 + 10 * seed + k)  # fmt: skip


def rule_truth(data: HillData, rules: HillRules, n_starts: int, seed: int, device: str) -> torch.Tensor:
    """The original test strategies against the pool under `rules` [n_test, n_pool]."""
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        return matchups(data.population, [data.ids[r] for r in data.test_rows], data.pool, STANDARD_CONDITION,
                        n_starts, seed=seed + 77, rules=rules, device=device, chunk=8192).cpu()  # fmt: skip


def load_or_make_truth(path: str, data: HillData, rules: HillRules, a: argparse.Namespace, log) -> torch.Tensor:
    test = [data.ids[r] for r in data.test_rows]
    if os.path.exists(path):
        obj = torch.load(path, weights_only=False)
        if obj["test"] != test or obj["pool"] != list(data.pool) or obj["rules"] != asdict(rules):
            raise ValueError(f"{path} holds other strategies or another rule")
        log.info("loaded %s", path)
        return obj["truth"]
    t0 = time.time()
    truth = rule_truth(data, rules, a.truth_starts, a.seed, a.device)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(dict(truth=truth, rules=asdict(rules), test=test, pool=list(data.pool), M=a.truth_starts), path)
    log.info("truth %s in %.0fs -> %s", tuple(truth.shape), time.time() - t0, path)
    return truth


def score(pred: torch.Tensor, truth: torch.Tensor) -> dict:
    rho = spearman(pred.numpy(), truth.numpy())
    return dict(spearman=float(np.nanmean(rho)), mae=float((pred - truth).abs().mean()), per=[float(x) for x in rho])


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    methods = a.methods.split(",")
    observe = {observes_rules(m) for m in methods}
    if len(observe) != 1:
        raise ValueError("methods that observe the rules and methods that do not need separate runs")
    observe = observe.pop()
    budgets = [int(x) for x in a.budgets.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    templates = {m: (RULE_CHECKPOINTS if observes_rules(m) else CHECKPOINTS).get(m.removesuffix(RULE_SUFFIX), "")
                 for m in methods}  # fmt: skip
    for item in a.checkpoint:
        m, template = item.split("=", 1)
        templates[m] = template

    rules = CHANGED_RULES[a.rule]
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, observe_rules=observe, device=a.device)
    log.info("records %s, rule %r: %s", tuple(data.records["state"].shape), a.rule, rules)
    truth = load_or_make_truth(a.truth or f"results/hill/rule_truth_{a.rule}_M{a.truth_starts}.pt", data, rules, a, log)
    opponents = [data.population[i]["params"] for i in data.pool]
    out_path = a.out or f"results/hill/rule_change_{a.rule}.json"
    out = json.loads(Path(out_path).read_text()) if os.path.exists(out_path) else {}

    def save(key: str, entry: dict, t0: float) -> None:
        out[key] = dict(entry, rule=a.rule, rules=asdict(rules))
        log.info("  %-22s Spearman %.4f  MAE %.4f  (%.0fs)", key, entry["spearman"], entry["mae"], time.time() - t0)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=1))

    for method in methods:
        for s in seeds:
            if method == "bc":
                choice = torch.load(a.bc_choice, weights_only=False)
                for k in budgets:
                    key = f"bc_ts{s}_k{k}"
                    if key in out:
                        continue
                    t0 = time.time()
                    cell = choice[f"bc-fair@k{k}"][STANDARD_CONDITION]
                    rec = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
                    pred = play_bc(rec, opponents, rules, cell["steps"], cell["wd"], s, k, a.n_starts, a.device)
                    save(key, dict(score(pred, truth), steps=cell["steps"], wd=cell["wd"]), t0)
                continue
            path = templates[method].format(seed=s)
            if not os.path.exists(path):
                log.info("  missing %s", path)
                continue
            model = load_method(method, path, a.device)
            for k in budgets:
                key = f"{method}_ts{s}_k{k}"
                if key in out:
                    continue
                t0 = time.time()
                rec = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
                pred = play_method(method, model, rec, k, opponents, rules, a.n_starts, a.device)
                save(key, score(pred, truth), t0)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    log.info("saved %s", out_path)


if __name__ == "__main__":
    main()
