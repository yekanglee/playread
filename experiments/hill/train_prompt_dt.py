"""Train Prompt-DT on the hill-game population and score it on held-out strategies.

Prompt-DT is trained by its own published procedure: offline imitation of recorded targets by mean
squared error, with no interactive imitation, and deterministic play conditioned on the record's mean
return. --no_rtg drops the return tokens (the paper's Prompt-MT-BC variant). Both variants are scored on
the validation strategies as well, so the one reported can be chosen without the test strategies.

    python experiments/hill/train_prompt_dt.py --train_seed 0
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
import torch

from playread.data.hill import build_hill_data, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_table
from playread.models.prompt_dt import PromptDT, PromptDTPlayer, read_records, train_prompt_dt
from playread.utils import setup

VALIDATION_BUDGETS = (1, 18)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group("data")
    data.add_argument("--seed", type=int, default=0, help="population, records and targets")
    data.add_argument("--n_extra", type=int, default=4500, help="extra training strategies")
    model = p.add_argument_group("model")
    model.add_argument("--d", type=int, default=128)
    model.add_argument("--layers", type=int, default=6)
    model.add_argument("--heads", type=int, default=4)
    model.add_argument("--max_steps", type=int, default=1024, help="recorded steps in the prompt")
    model.add_argument("--K", type=int, default=20, help="steps of the current episode in context")
    model.add_argument("--no_rtg", action="store_true", help="no return tokens (Prompt-MT-BC)")
    train = p.add_argument_group("training")
    train.add_argument("--train_seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--batch_size", type=int, default=32)
    train.add_argument("--lr", type=float, default=3e-4)
    ev = p.add_argument_group("evaluation")
    ev.add_argument("--budgets", default="1,6,18")
    ev.add_argument("--conditions", default="4,8")
    ev.add_argument("--n_starts", type=int, default=8)
    ev.add_argument("--subset_seed", type=int, default=7)
    ev.add_argument("--truth", default="results/hill/truth32.pt")
    ev.add_argument("--validation", default="results/hill/validation.pt", help="empty to skip validation")
    io = p.add_argument_group("io")
    io.add_argument("--checkpoint", default="", help="load instead of training when the file exists")
    io.add_argument("--out", default="")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def run_name(a: argparse.Namespace) -> str:
    variant = "prompt_mt_bc" if a.no_rtg else "prompt_dt"
    name = f"{variant}_d{a.d}_l{a.layers}_x{a.n_extra}_ep{a.epochs}_ts{a.train_seed}"
    return name + (f"_pop{a.seed}" if a.seed else "")


def main() -> None:
    a = parse_args()
    log = setup()
    name = run_name(a)
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    out = a.out or f"results/hill/{name}.pt"
    store = ResultStore(out, truth, data.test_families, log.info)
    opponents = [data.population[i]["params"] for i in data.pool]
    conditions = list(map(int, a.conditions.split(",")))

    torch.manual_seed(1000 + a.train_seed)
    model = PromptDT(d=a.d, layers=a.layers, heads=a.heads, max_steps=a.max_steps, K=a.K, use_rtg=not a.no_rtg,
                     state_dim=data.records["state"].shape[-1]).to(a.device)  # fmt: skip
    log.info("%s: %.2fM parameters", name, sum(p.numel() for p in model.parameters()) / 1e6)
    checkpoint = a.checkpoint or f"checkpoints/hill/{name}.ckpt"
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=a.device))
        log.info("loaded %s", checkpoint)
    else:
        train_prompt_dt(model, data.records, data.targets, data.train_rows, epochs=a.epochs, batch_size=a.batch_size,
                        lr=a.lr, seed=a.train_seed, device=a.device, name=name, log=log.info)  # fmt: skip
        os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    model.eval()
    model.requires_grad_(False)

    if a.validation:
        validation = torch.load(a.validation, weights_only=False)
        n_val = validation["records"]["state"].shape[0]
        path = out[:-3] + "_validation.json"
        scores = {}
        if os.path.exists(path):
            with open(path) as f:
                scores = json.load(f)
        for k in VALIDATION_BUDGETS:
            cache, target = read_records(
                model, sample_record(validation["records"], range(n_val), k, a.subset_seed + k), 4242 + k, a.device
            )
            for c in conditions:
                if f"k{k}_c{c}" in scores:
                    continue
                torch.manual_seed(4400 + 100 * a.train_seed + 10 * k + c)
                pred = payoff_table(partial(PromptDTPlayer, model, cache, target), n_val, opponents, c, a.n_starts,
                                    device=a.device)  # fmt: skip
                scores[f"k{k}_c{c}"] = float(np.nanmean(spearman(pred.numpy(), validation["truth"][c].numpy())))
                log.info("validation k=%d condition %d: Spearman %.4f", k, c, scores[f"k{k}_c{c}"])
                with open(path, "w") as f:
                    json.dump(scores, f, indent=1)
        log.info("validation criterion %.4f", np.mean(list(scores.values())))

    n_test = len(data.test_rows)
    for k in map(int, a.budgets.split(",")):
        key = f"{name}@k{k}"
        if all(store.has(key, c) for c in conditions):
            continue
        cache, target = read_records(
            model, sample_record(data.records, data.test_rows, k, a.subset_seed + k), 4242 + k, a.device
        )
        log.info("k=%d: prompt of %d tokens per strategy", k, cache[0][0].shape[2])
        for c in conditions:
            if not store.has(key, c):
                pred = payoff_table(partial(PromptDTPlayer, model, cache, target), n_test, opponents, c, a.n_starts,
                                    device=a.device)  # fmt: skip
                store.add(key, c, pred)
    log.info("done")


if __name__ == "__main__":
    main()
