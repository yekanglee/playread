"""Search over the design of PlayRead, scored on validation strategies only.

One configuration per run: retrieval keys (flat, relational, split3), key window, moment spacing, width and
depth, or the hybrid reader. Each is trained with the Table 1 recipe on a shortened schedule, at most
--max_moments moments per strategy, and scored on the validation strategies of make_validation.py (the test
strategies are never read). Criterion, declared before the runs: the mean Spearman over k in {1, 18} and
conditions 4 and 8. The nine configurations of the appendix and the hybrid:

    python experiments/hill/design_search.py --stride 5 --window 1      # the reader of the paper, at width 144
    python experiments/hill/design_search.py --stride 1 --window 1
    python experiments/hill/design_search.py --stride 5 --window 5
    python experiments/hill/design_search.py --stride 1 --window 5
    python experiments/hill/design_search.py --keys relational --window 5
    python experiments/hill/design_search.py --keys split3 --window 5 --d 128
    python experiments/hill/design_search.py --keys split3 --window 5 --d 112 --layers 6
    python experiments/hill/design_search.py --d 128 --layers 6
    python experiments/hill/design_search.py --d 112 --layers 6
    python experiments/hill/design_search.py --hybrid --d 128
"""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import partial

import numpy as np
import torch

from playread.data.hill import build_hill_data, sample_record
from playread.evaluation.metrics import spearman
from playread.evaluation.rollout import payoff_table
from playread.games.hill import TRAIN_CONDITIONS
from playread.models.hybrid import HybridReader
from playread.models.playread import PlayRead
from playread.training.imitation import train_imitation
from playread.training.interactive import InteractiveImitation
from playread.utils import setup

RECORD_SIZES = (1, 2, 3, 6, 12, 18)
TARGET_ROUNDS = 8
READ_SEED = 4242  # moments beyond --max_moments at budget k are dropped by a generator seeded READ_SEED + k


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="population, records and targets")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--keys", choices=["flat", "relational", "split3"], default="flat")
    p.add_argument("--hybrid", action="store_true", help="memory of moments and the raw record in one reader")
    p.add_argument("--stride", type=int, default=5, help="a moment every this many steps")
    p.add_argument("--window", type=int, default=1, help="steps in a retrieval key")
    p.add_argument("--max_moments", type=int, default=512)
    p.add_argument("--max_steps", type=int, default=1024, help="hybrid: recorded steps in the context")
    p.add_argument("--d", type=int, default=144)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--copies", type=int, default=2)
    p.add_argument("--beta_fraction", type=float, default=0.5)
    p.add_argument("--budgets", default="1,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--validation", default="results/hill/validation.pt")
    p.add_argument("--out_dir", default="results/hill/design_search")
    p.add_argument("--checkpoint", default="", help="load instead of training when the file exists")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def run_name(a: argparse.Namespace) -> str:
    return (f"{'hybrid' if a.hybrid else a.keys}_s{a.stride}_L{a.window}_c{a.max_moments}_d{a.d}_l{a.layers}"
            f"_ep{a.epochs}_dag{a.copies}b{a.beta_fraction}_ts{a.train_seed}")  # fmt: skip


def build_model(a: argparse.Namespace) -> PlayRead:
    if a.hybrid:
        model = HybridReader(window=a.window, stride=a.stride, d=a.d, dk=a.d // 2, layers=a.layers,
                             max_steps=a.max_steps)  # fmt: skip
    else:
        model = PlayRead(keys=a.keys, window=a.window, stride=a.stride, d=a.d, dk=a.d // 2, layers=a.layers)
    model.max_moments = a.max_moments
    return model


def score(model: PlayRead, validation: dict, opponents: list[dict], a: argparse.Namespace, log) -> dict:
    records, n = validation["records"], validation["records"]["state"].shape[0]
    scores = {}
    for k in map(int, a.budgets.split(",")):
        rec = sample_record(records, range(n), k, a.subset_seed + k)
        with torch.no_grad():
            read = model.memory(*(rec[x].to(a.device) for x in ("state", "action", "opp_action")),
                                generator=torch.Generator().manual_seed(READ_SEED + k))  # fmt: skip
            memory = ([p.repeat(a.n_starts, 1, 1) for p in read[0]], read[1].repeat(a.n_starts, 1, 1), *read[2:])
        for c in map(int, a.conditions.split(",")):
            with torch.no_grad():
                pred = payoff_table(partial(model.player, memory), n, opponents, c, a.n_starts, device=a.device)
            truth = validation["truth"][c]
            rho = float(np.nanmean(spearman(pred.numpy(), truth.numpy())))
            scores[f"k{k}_e{c}"] = dict(spearman=rho, mae=float((pred - truth).abs().mean()))
            log.info("validation k=%d condition %d: Spearman %.4f", k, c, rho)
    return scores


def main() -> None:
    a = parse_args()
    log = setup()
    name = run_name(a)
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = f"{a.out_dir}/{name}.json"
    if os.path.exists(out_path):
        log.info("%s exists; nothing to do", out_path)
        return
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, n_target_rounds=TARGET_ROUNDS, device=a.device)
    validation = torch.load(a.validation)

    torch.manual_seed(1000 + a.train_seed)
    model = build_model(a).to(a.device)
    log.info("%s: %.2fM parameters, %d training strategies", name,
             sum(p.numel() for p in model.parameters()) / 1e6, len(data.train_rows))  # fmt: skip
    checkpoint = a.checkpoint or f"{a.out_dir}/{name}.ckpt"
    start = time.time()
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=a.device))
        log.info("loaded %s", checkpoint)
    else:
        interactive = InteractiveImitation(data.params(range(len(data.ids))), data.train_rows, TRAIN_CONDITIONS,
                                           copies=a.copies, beta_fraction=a.beta_fraction)  # fmt: skip
        train_imitation(model, data.records, data.targets, data.train_rows, epochs=a.epochs, batch_size=32, lr=3e-4,
                        seed=a.train_seed, record_sizes=RECORD_SIZES, interactive=interactive, device=a.device,
                        name=name, log=log.info)  # fmt: skip
        torch.save(model.state_dict(), checkpoint)
    train_seconds = time.time() - start
    model.eval()

    opponents = [data.population[i]["params"] for i in data.pool]
    scores = score(model, validation, opponents, a, log)
    out = dict(name=name, keys="hybrid" if a.hybrid else a.keys, stride=a.stride, window=a.window,
               max_moments=a.max_moments, d=a.d, layers=a.layers, epochs=a.epochs, train_seconds=train_seconds,
               scores=scores, criterion=float(np.mean([s["spearman"] for s in scores.values()])))  # fmt: skip
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    log.info("%s criterion %.4f; saved %s", name, out["criterion"], out_path)


if __name__ == "__main__":
    main()
