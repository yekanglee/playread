"""Train the context-window reader with PlayRead's recipe and score it on held-out strategies.

The record enters one causal transformer as a prompt of at most --max_steps recorded steps, in the style of
Prompt-DT, and the live match attends to it. Everything else is the PlayRead run of Table 1: the same data,
record sizes, targets, interactive imitation, test strategies, records, truth and scoring. This is the
recipe-equalized row of the full results table (5000 strategies with 2 interactive matches, 500 strategies
with --n_extra 0 --copies 4) and the reader the PPO-agent and round-robin experiments load.

    python experiments/hill/train_context_window.py --train_seed 0
    python experiments/hill/train_context_window.py --train_seed 0 --n_extra 0 --copies 4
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
from playread.models.context_window import ContextWindowReader
from playread.training.imitation import train_imitation
from playread.training.interactive import InteractiveImitation
from playread.training.memory_tuning import context_window_prompt
from playread.utils import setup

RECORD_SIZES = (1, 2, 3, 6, 12, 18)
TARGET_ROUNDS = 8
PROMPT_SEED = 4242  # prompt segments of budget k are drawn from PROMPT_SEED + k, the same for every strategy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group("data")
    data.add_argument("--seed", type=int, default=0, help="population, records and targets")
    data.add_argument("--n_extra", type=int, default=4500, help="extra training strategies")
    data.add_argument("--observe_rules", action="store_true", help="states carry the physics parameters")
    model = p.add_argument_group("model")
    model.add_argument("--d", type=int, default=128)
    model.add_argument("--layers", type=int, default=6)
    model.add_argument("--heads", type=int, default=4)
    model.add_argument("--max_steps", type=int, default=1024, help="longest prompt, in recorded steps")
    model.add_argument("--no_live_history", action="store_true", help="live steps see the prompt and themselves only")
    train = p.add_argument_group("training")
    train.add_argument("--train_seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--batch_size", type=int, default=32)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--no_interactive", action="store_true", help="imitation on recorded targets only")
    train.add_argument("--copies", type=int, default=2, help="interactive matches per strategy and batch")
    train.add_argument("--beta_fraction", type=float, default=0.5)
    train.add_argument("--random_rules", action="store_true", help="interactive matches under random physics")
    ev = p.add_argument_group("evaluation")
    ev.add_argument("--budgets", default="1,6,18")
    ev.add_argument("--conditions", default="4,8")
    ev.add_argument("--n_starts", type=int, default=8)
    ev.add_argument("--subset_seed", type=int, default=7)
    ev.add_argument("--mean_actions", action="store_true", help="also score the mean action")
    ev.add_argument("--truth", default="", help="default results/hill/truth32.pt (truth32_seed<seed>.pt for --seed)")
    io = p.add_argument_group("io")
    io.add_argument("--checkpoint", default="", help="load instead of training when the file exists")
    io.add_argument("--out", default="")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def run_name(a: argparse.Namespace) -> str:
    parts = [f"context_window_d{a.d}_l{a.layers}"]
    if a.max_steps != 1024:
        parts.append(f"c{a.max_steps}")
    parts += [f"x{a.n_extra}", f"ep{a.epochs}"]
    if a.no_live_history:
        parts.append("nohist")
    if not a.no_interactive:
        parts.append(f"dag{a.copies}b{a.beta_fraction}")
    parts += [k for k, on in {"rulernd": a.random_rules, "ruleobs": a.observe_rules}.items() if on]
    parts.append(f"ts{a.train_seed}")
    if a.seed:
        parts.append(f"pop{a.seed}")
    return "_".join(parts)


def main() -> None:
    a = parse_args()
    log = setup()
    name = run_name(a)
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, n_target_rounds=TARGET_ROUNDS,
                           observe_rules=a.observe_rules, device=a.device)  # fmt: skip
    truth_path = a.truth or ("results/hill/truth32.pt" if a.seed == 0 else f"results/hill/truth32_seed{a.seed}.pt")
    truth = load_truth(truth_path, data.test, data.pool)
    store = ResultStore(a.out or f"results/hill/{name}.pt", truth, data.test_families, log.info)

    torch.manual_seed(1000 + a.train_seed)
    model = ContextWindowReader(
        d=a.d, layers=a.layers, heads=a.heads, max_steps=a.max_steps, live_history=not a.no_live_history,
        state_dim=data.records["state"].shape[-1],
    ).to(a.device)  # fmt: skip
    log.info("%s: %.2fM parameters, %d training strategies", name,
             sum(p.numel() for p in model.parameters()) / 1e6, len(data.train_rows))  # fmt: skip
    checkpoint = a.checkpoint or f"checkpoints/hill/{name}.ckpt"
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=a.device))
        log.info("loaded %s", checkpoint)
    else:
        interactive = None if a.no_interactive else InteractiveImitation(
            data.params(range(len(data.ids))), data.train_rows, TRAIN_CONDITIONS, copies=a.copies,
            beta_fraction=a.beta_fraction, random_rules=a.random_rules,
        )  # fmt: skip
        train_imitation(model, data.records, data.targets, data.train_rows, epochs=a.epochs, batch_size=a.batch_size,
                        lr=a.lr, seed=a.train_seed, record_sizes=RECORD_SIZES, interactive=interactive,
                        device=a.device, name=name, log=log.info)  # fmt: skip
        os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    opponents = [data.population[i]["params"] for i in data.pool]
    n_test = len(data.test_rows)
    for k in map(int, a.budgets.split(",")):
        rec = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
        cache = context_window_prompt(model, rec, a.device, PROMPT_SEED + k)
        log.info("k=%d: prompt of %d steps per strategy", k, cache[0][0].shape[2])
        for deterministic in (False, True) if a.mean_actions else (False,):
            key = f"{name}@k{k}" + ("-det" if deterministic else "")
            for c in map(int, a.conditions.split(",")):
                if store.has(key, c):
                    continue
                with torch.no_grad():
                    pred = payoff_table(partial(model.player, cache, deterministic), n_test, opponents, c, a.n_starts,
                                        observe_rules=a.observe_rules, device=a.device)  # fmt: skip
                store.add(key, c, pred)
    log.info("done")


if __name__ == "__main__":
    main()
