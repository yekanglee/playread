"""Train PlayRead on the hill-game population and score it on held-out strategies.

The defaults train the reader of Table 1. Ablations of Table 2 and Table 6 switch off one part:
--no_retrieval, --no_live_history (with --window 1), --no_future, --no_own_actions. Each budget k reads a
record of k probe episodes per test strategy and plays the inferred policy against the evaluation pool.

    python experiments/hill/train_playread.py --train_seed 0
"""

from __future__ import annotations

import argparse
import os
from functools import partial

import torch

from playread.data.hill import build_hill_data, sample_record
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_table
from playread.games.hill import TRAIN_CONDITIONS
from playread.models.playread import PlayRead, repeat_memory
from playread.training.imitation import TargetPairing, train_imitation
from playread.training.interactive import InteractiveImitation
from playread.utils import setup

RECORD_SIZES = (1, 2, 3, 6, 12, 18)
TARGET_ROUNDS = 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group("data")
    data.add_argument("--seed", type=int, default=0, help="population, records and targets")
    data.add_argument("--n_extra", type=int, default=4500, help="extra training strategies")
    data.add_argument("--targets", choices=["random", "covering", "replay"], default="random")
    data.add_argument("--observe_rules", action="store_true", help="states carry the physics parameters")
    model = p.add_argument_group("model")
    model.add_argument("--keys", choices=["flat", "split3", "relational"], default="flat")
    model.add_argument("--window", type=int, default=1)
    model.add_argument("--d", type=int, default=128)
    model.add_argument("--layers", type=int, default=4)
    model.add_argument("--no_future", action="store_true")
    model.add_argument("--no_retrieval", action="store_true")
    model.add_argument("--no_live_history", action="store_true")
    model.add_argument("--no_own_actions", action="store_true")
    train = p.add_argument_group("training")
    train.add_argument("--train_seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--batch_size", type=int, default=32)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--no_interactive", action="store_true", help="imitation on recorded targets only")
    train.add_argument("--copies", type=int, default=2, help="interactive matches per strategy and batch")
    train.add_argument("--beta_fraction", type=float, default=0.5)
    train.add_argument("--random_rules", action="store_true", help="interactive matches under random physics")
    train.add_argument(
        "--paired_targets",
        action="store_true",
        help="targets share a condition (with --targets replay, also the opponent) with the record",
    )
    ev = p.add_argument_group("evaluation")
    ev.add_argument("--budgets", default="1,6,18")
    ev.add_argument("--conditions", default="4,8")
    ev.add_argument("--n_starts", type=int, default=8)
    ev.add_argument("--subset_seed", type=int, default=7)
    ev.add_argument("--sampled_only", action="store_true", help="skip the mean-action play")
    ev.add_argument("--truth", default="results/hill/truth32.pt")
    io = p.add_argument_group("io")
    io.add_argument("--checkpoint", default="", help="load instead of training when the file exists")
    io.add_argument("--out", default="")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def run_name(a: argparse.Namespace) -> str:
    parts = [f"{a.keys}-L{a.window}", f"x{a.n_extra}", f"d{a.d}", f"l{a.layers}", f"ep{a.epochs}"]
    flags = {"nown": a.no_own_actions, "nofut": a.no_future, "noret": a.no_retrieval, "nohist": a.no_live_history}
    parts += [k for k, on in flags.items() if on]
    if not a.no_interactive:
        parts.append(f"dag{a.copies}b{a.beta_fraction}")
    parts += [k for k, on in {"rulernd": a.random_rules, "ruleobs": a.observe_rules}.items() if on]
    if a.paired_targets:
        parts.append("sameopp" if a.targets == "replay" else "samecond")
    parts.append(f"ts{a.train_seed}")
    if a.seed:
        parts.append(f"pop{a.seed}")
    return "_".join(parts)


def main() -> None:
    a = parse_args()
    log = setup()
    name = run_name(a)
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, n_target_rounds=TARGET_ROUNDS, targets=a.targets,
                           observe_rules=a.observe_rules, device=a.device)  # fmt: skip
    log.info(
        "records %s, targets %s, %d training strategies",
        tuple(data.records["state"].shape),
        tuple(data.targets["state"].shape),
        len(data.train_rows),
    )
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out or f"results/hill/playread_{name}.pt", truth, data.test_families, log.info)

    torch.manual_seed(1000 + a.train_seed)
    model = PlayRead(
        keys=a.keys, window=a.window, value_future=not a.no_future, d=a.d, dk=a.d // 2, layers=a.layers,
        own_actions=not a.no_own_actions, retrieval=not a.no_retrieval, live_history=not a.no_live_history,
        state_dim=data.records["state"].shape[-1],
    ).to(a.device)  # fmt: skip
    log.info("%s: %.2fM parameters", name, sum(p.numel() for p in model.parameters()) / 1e6)
    checkpoint = a.checkpoint or f"checkpoints/hill/playread_{name}.ckpt"
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=a.device))
        log.info("loaded %s", checkpoint)
    else:
        pairing = None
        if a.paired_targets:
            n = data.records["condition"].shape[0]
            pairing = TargetPairing(
                data.records["condition"], data.targets["condition"], TARGET_ROUNDS, seed=5003 + a.train_seed,
                record_opponent=data.records["probe"].repeat(n, 1) if a.targets == "replay" else None,
                target_opponent=data.targets.get("opp"),
            )  # fmt: skip
        interactive = None if a.no_interactive else InteractiveImitation(
            data.params(range(len(data.ids))), data.train_rows, TRAIN_CONDITIONS, copies=a.copies,
            beta_fraction=a.beta_fraction, random_rules=a.random_rules,
        )  # fmt: skip
        train_imitation(model, data.records, data.targets, data.train_rows, epochs=a.epochs, batch_size=a.batch_size,
                        lr=a.lr, seed=a.train_seed, record_sizes=RECORD_SIZES, interactive=interactive,
                        pairing=pairing, device=a.device, name=name, log=log.info)  # fmt: skip
        os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    model.eval()

    opponents = [data.population[i]["params"] for i in data.pool]
    n_test = len(data.test_rows)
    for k in map(int, a.budgets.split(",")):
        rec = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
        with torch.no_grad():
            memory = repeat_memory(
                model.memory(*(rec[x].to(a.device) for x in ("state", "action", "opp_action"))), a.n_starts
            )
        for deterministic in (False,) if a.sampled_only else (False, True):
            key = f"{name}@k{k}" + ("-det" if deterministic else "")
            for c in map(int, a.conditions.split(",")):
                if store.has(key, c):
                    continue
                pred = payoff_table(partial(model.player, memory, deterministic), n_test, opponents, c, a.n_starts,
                                    observe_rules=a.observe_rules, device=a.device)  # fmt: skip
                store.add(key, c, pred)
    log.info("done")


if __name__ == "__main__":
    main()
