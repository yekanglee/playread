"""Train a baseline on the hill-game population and score it on held-out strategies.

Every baseline sees the same training population, records and targets as PlayRead.

Readers that play (one policy per test strategy, inferred from its record):
    cnp           conditional neural process, the record mean-pooled into one vector
    anp           attentive neural process, cross-attention from the current state to recorded steps
    set_encoder   a transformer over recorded steps pooled into one embedding (TAO, OMIS)
    finetuned_bc  a policy pretrained on the population, fine-tuned on each record (Maia4All)
Readers that regress payoffs from outcome labels (no play, the same prediction under every condition):
    embedding     contrastive trajectory encoder plus an antisymmetric pairwise readout
    elo           Elo ratings from 40% of each test strategy's results against the pool, the optimizer
                  configuration chosen on held-out results
    blade_chest   Blade-Chest ratings, fitted in the same way

The defaults are the Table 1 baselines.

    python experiments/hill/train_baselines.py --method cnp --train_seed 0
"""

from __future__ import annotations

import argparse
import itertools
import os
from functools import partial

import torch
from torch import Tensor

from playread.baselines.bc import MLPPolicy
from playread.baselines.embedding import encode_all, train_encoder, train_readout
from playread.baselines.neural_process import (
    ANP,
    CNP,
    ANPPolicy,
    CNPPolicy,
    anp_context,
    train_anp,
    train_cnp,
)
from playread.baselines.ratings import blade_chest_fit, elo_fit
from playread.baselines.set_encoder import (
    SetEncoderPolicy,
    SetEncoderReader,
    finetune_policy,
    pretrain_policy,
    set_encoder_embed,
    train_set_encoder,
)
from playread.data.hill import HillData, build_hill_data, matchups, population_margins, sample_record
from playread.evaluation.results import ResultStore, load_truth
from playread.evaluation.rollout import payoff_rows, payoff_table
from playread.games.hill import STANDARD_CONDITION, TRAIN_CONDITIONS
from playread.training.interactive import InteractiveImitation
from playread.utils import setup

RECORD_SIZES = (1, 2, 3, 6, 12, 18)
PLAYING = ("cnp", "anp", "set_encoder", "finetuned_bc")
FROM_OUTCOMES = ("embedding", "elo", "blade_chest")
SIZE = {"cnp": (512, 3), "anp": (256, 2), "set_encoder": (256, 2)}  # width, depth
# optimizer configurations of the ratings: steps, learning rate, weight decay; the rank is 0 for Elo
RATING_GRID = ((2000, 8000, 20000), (0.05, 0.01), (1e-4, 1e-6))
BLADE_CHEST_RANKS = (4, 16)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=PLAYING + FROM_OUTCOMES, required=True)
    data = p.add_argument_group("data")
    data.add_argument("--seed", type=int, default=0, help="population, records and targets")
    data.add_argument("--n_extra", type=int, default=4500, help="extra training strategies")
    data.add_argument("--observe_rules", action="store_true", help="states carry the physics parameters")
    model = p.add_argument_group("readers (cnp, anp, set_encoder)")
    model.add_argument("--width", type=int, default=None, help="default: 512 (cnp), 256 (anp, set_encoder)")
    model.add_argument("--depth", type=int, default=None, help="default: 3 (cnp), 2 (anp, set_encoder)")
    model.add_argument("--max_points", type=int, default=1024, help="recorded steps read per strategy (anp, set)")
    train = p.add_argument_group("training")
    train.add_argument("--train_seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--no_interactive", action="store_true", help="imitation on recorded targets only")
    train.add_argument("--copies", type=int, default=4, help="interactive matches per strategy and batch")
    train.add_argument("--beta_fraction", type=float, default=0.5)
    train.add_argument("--random_rules", action="store_true", help="interactive matches under random physics")
    train.add_argument("--cnp_lr", type=float, default=1e-3, help="cnp; 3e-4 for the random-physics reader of Table 18")
    train.add_argument("--pretrain_epochs", type=int, default=30, help="finetuned_bc")
    train.add_argument("--finetune_steps", type=int, default=300, help="finetuned_bc")
    train.add_argument("--finetune_lr", type=float, default=3e-4, help="finetuned_bc")
    train.add_argument("--encoder_epochs", type=int, default=60, help="embedding")
    train.add_argument("--readout_steps", type=int, default=5000, help="embedding")
    train.add_argument("--label_starts", type=int, default=2, help="starts per outcome label")
    train.add_argument("--observed_fraction", type=float, default=0.4, help="results seen by elo and blade_chest")
    ev = p.add_argument_group("evaluation")
    ev.add_argument("--budgets", default="1,6,18")
    ev.add_argument("--conditions", default="4,8")
    ev.add_argument("--n_starts", type=int, default=8)
    ev.add_argument("--subset_seed", type=int, default=7)
    ev.add_argument("--truth", default="results/hill/truth32.pt")
    io = p.add_argument_group("io")
    io.add_argument("--checkpoint", default="", help="load instead of training when the file exists")
    io.add_argument("--labels", default="", help="cache of the outcome labels (embedding, elo, blade_chest)")
    io.add_argument("--out", default="")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    width, depth = SIZE.get(a.method, (None, None))
    a.width = a.width or width
    a.depth = a.depth or depth
    return a


def run_name(a: argparse.Namespace) -> str:
    parts = [a.method]
    if a.method in SIZE:
        parts.append(f"d{a.width}x{a.depth}")
    parts.append(f"x{a.n_extra}")
    if a.method in SIZE and not a.no_interactive:
        parts.append("dag")
    parts += [k for k, on in {"rulernd": a.random_rules, "ruleobs": a.observe_rules}.items() if on]
    if a.method not in ("elo", "blade_chest"):
        parts.append(f"ts{a.train_seed}")
    if a.seed:
        parts.append(f"pop{a.seed}")
    return "_".join(parts)


def build_reader(a: argparse.Namespace, data: HillData, log) -> torch.nn.Module:
    """A trained cnp, anp or set encoder, loaded from its checkpoint when it exists."""
    state_dim = data.records["state"].shape[-1]
    name = run_name(a)
    checkpoint = a.checkpoint or f"checkpoints/hill/{name}.ckpt"
    if os.path.exists(checkpoint):
        model = {
            "cnp": lambda: CNP(a.width, a.depth, state_dim),
            "anp": lambda: ANP(a.width, a.depth, state_dim=state_dim),
            "set_encoder": lambda: SetEncoderReader(a.width, a.depth, state_dim=state_dim),
        }[a.method]().to(a.device)
        model.load_state_dict(torch.load(checkpoint, map_location=a.device))
        log.info("loaded %s", checkpoint)
        # Parameters are not frozen here, as in the released evaluation runs: on a GPU, attention in the
        # ANP reads differently in the last bits when they are, which changes the matches.
        return model.eval()
    interactive = None if a.no_interactive else InteractiveImitation(
        data.params(range(len(data.ids))), data.train_rows, TRAIN_CONDITIONS, copies=a.copies,
        beta_fraction=a.beta_fraction, random_rules=a.random_rules,
    )  # fmt: skip
    common = dict(epochs=a.epochs, seed=a.train_seed, interactive=interactive, device=a.device, log=log.info)
    rows = data.train_rows
    if a.method == "cnp":
        model = train_cnp(data.records, data.targets, rows, record_sizes=RECORD_SIZES, d=a.width, depth=a.depth,
                          lr=a.cnp_lr, **common)  # fmt: skip
    elif a.method == "anp":
        model = train_anp(data.records, data.targets, rows, max_points=a.max_points, d=a.width, layers=a.depth,
                          **common)  # fmt: skip
    else:
        model = train_set_encoder(data.records, data.targets, rows, d=a.width, layers=a.depth, **common)
    os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    return model


def play_readers(a: argparse.Namespace, data: HillData, store: ResultStore, log) -> None:
    """Score a reader that plays: per budget, read each test strategy's record and play the pool."""
    name = run_name(a)
    opponents = [data.population[i]["params"] for i in data.pool]
    n_test = len(data.test_rows)
    if a.method == "finetuned_bc":
        checkpoint = a.checkpoint or f"checkpoints/hill/{name}_pretrained.ckpt"
        loaded = os.path.exists(checkpoint)
        # Without pretraining epochs this initializes the network as training does, so the global random
        # stream the matches below draw from is the same whether the weights are trained or loaded.
        base = pretrain_policy(data.targets, data.train_rows, epochs=0 if loaded else a.pretrain_epochs,
                               seed=a.train_seed, device=a.device, log=log.info)  # fmt: skip
        if loaded:
            base.load_state_dict(torch.load(checkpoint, map_location=a.device))
            log.info("loaded %s", checkpoint)
        else:
            os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
            torch.save(base.state_dict(), checkpoint)
    else:
        model = build_reader(a, data, log)
        log.info("%s: %.2fM parameters", name, sum(p.numel() for p in model.parameters()) / 1e6)

    for k in map(int, a.budgets.split(",")):
        key = f"{name}@k{k}"
        conditions = [c for c in map(int, a.conditions.split(",")) if not store.has(key, c)]
        if not conditions:
            continue
        rec = sample_record(data.records, data.test_rows, k, a.subset_seed + k)
        if a.method == "finetuned_bc":
            players = [
                MLPPolicy(finetune_policy(base, rec["state"][i], rec["action"][i], steps=a.finetune_steps,
                                          lr=a.finetune_lr, device=a.device))
                for i in range(n_test)
            ]  # fmt: skip
            log.info("fine-tuned %d policies on k=%d episodes", n_test, k)
            for c in conditions:
                store.add(key, c, payoff_rows(players, opponents, c, a.n_starts, device=a.device))
            continue
        if a.method == "cnp":
            with torch.no_grad():
                r = model.embed(rec["state"].flatten(1, 2).to(a.device), rec["action"].flatten(1, 2).to(a.device))
            r = r.repeat(a.n_starts, 1)
            make_player = partial(CNPPolicy, model, r)
        elif a.method == "anp":
            ctx = anp_context(model, rec["state"], rec["action"], a.max_points, seed=123 + k, device=a.device)
            make_player = partial(ANPPolicy, model, ctx)
        else:
            z = set_encoder_embed(model, rec["state"], rec["action"], a.max_points, seed=321 + k, device=a.device)
            make_player = partial(SetEncoderPolicy, model, z)
        for c in conditions:
            with torch.no_grad():
                pred = payoff_table(make_player, n_test, opponents, c, a.n_starts, observe_rules=a.observe_rules,
                                    device=a.device)  # fmt: skip
            store.add(key, c, pred)


def outcome_labels(a: argparse.Namespace, data: HillData, log) -> tuple[Tensor, Tensor]:
    path = a.labels or f"results/hill/labels_x{a.n_extra}_seed{a.seed}_M{a.label_starts}.pt"
    if os.path.exists(path):
        margins = torch.load(path)
        mask = torch.ones_like(margins)
        diagonal = torch.arange(len(data.train))
        mask[diagonal, diagonal] = 0.0
        log.info("loaded labels %s", path)
        return margins, mask
    margins, mask = population_margins(data, a.label_starts, seed=a.seed + 5, device=a.device)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(margins, path)
    return margins, mask


def rating_inputs(a: argparse.Namespace, data: HillData, margins: Tensor, mask: Tensor):
    """The margin matrix the ratings are fitted to, over training rows then test strategies.

    Returns the matrix with its mask, filled with the population's labels (made antisymmetric), and the
    test strategies' results against the pool with the mask of the share that is observed. The results
    come from matches independent of the ground truth.
    """
    dev = a.device
    n_train, n_test = len(data.train_rows), len(data.test)
    n_cols, n_pool = len(data.train), len(data.pool)  # the pool are the first training rows
    y = torch.zeros(n_train + n_test, n_train + n_test, device=dev)
    m = torch.zeros_like(y)
    y[:n_train, :n_cols] = margins.to(dev)
    m[:n_train, :n_cols] = mask.to(dev)
    y[:n_cols, :n_train] = torch.where(m[:n_cols, :n_train] > 0, y[:n_cols, :n_train], -y[:n_train, :n_cols].T)
    m[:n_cols, :n_train] = torch.maximum(m[:n_cols, :n_train], mask.T.to(dev))
    results = matchups(data.population, data.test, data.pool, STANDARD_CONDITION, a.label_starts, seed=a.seed + 77,
                       device=dev).to(dev)  # fmt: skip
    generator = torch.Generator().manual_seed(1)
    observed = (torch.rand(n_test, n_pool, generator=generator) < a.observed_fraction).float().to(dev)
    return y, m, results, observed


def with_results(y: Tensor, m: Tensor, results: Tensor, cells: Tensor) -> tuple[Tensor, Tensor]:
    """A copy of the matrix with the test strategies' results in the given cells."""
    n_test, n_pool = results.shape
    n_train = y.shape[0] - n_test
    y, m = y.clone(), m.clone()
    y[n_train:, :n_pool], m[n_train:, :n_pool] = results, cells
    y[:n_pool, n_train:], m[:n_pool, n_train:] = -results.T, cells.T
    return y, m


def fit_ratings(a: argparse.Namespace, data: HillData, margins: Tensor, mask: Tensor, log) -> Tensor:
    """Ratings fitted with an optimizer configuration chosen on held-out observed results.

    A fifth of each test strategy's observed results is held out, every configuration is fitted to the
    rest and scored on them, and the chosen one is refitted to all observed results. No ground truth is
    used. Returns the predicted margins of the test strategies against the pool.
    """
    y, m, results, observed = rating_inputs(a, data, margins, mask)
    n_train, n_pool = len(data.train_rows), len(data.pool)
    generator = torch.Generator().manual_seed(11)
    held = (torch.rand(*observed.shape, generator=generator) < 0.2).float().to(a.device) * observed
    log.info("observed results %d, of which %d held out", int(observed.sum()), int(held.sum()))

    def fit(y: Tensor, m: Tensor, steps: int, lr: float, weight_decay: float, rank: int) -> Tensor:
        cfg = dict(steps=steps, lr=lr, weight_decay=weight_decay)
        pred = elo_fit(y, m, **cfg) if rank == 0 else blade_chest_fit(y, m, rank, **cfg)
        return pred[n_train:, :n_pool]

    y_fit, m_fit = with_results(y, m, results, observed - held)
    ranks = (0,) if a.method == "elo" else BLADE_CHEST_RANKS
    best, best_mse = None, float("inf")
    for config in itertools.product(*RATING_GRID, ranks):
        pred = fit(y_fit, m_fit, *config)
        mse = float((((pred - results) ** 2) * held).sum() / held.sum())
        log.info("steps %d lr %g weight decay %g rank %d: held-out mse %.4f", *config, mse)
        if mse < best_mse:
            best, best_mse = config, mse
    log.info("chosen: steps %d lr %g weight decay %g rank %d", *best)
    return fit(*with_results(y, m, results, observed), *best).cpu()


def regress_outcomes(a: argparse.Namespace, data: HillData, store: ResultStore, log) -> None:
    """Score a reader that predicts payoffs from outcome labels. Its prediction ignores the condition."""
    name = run_name(a)
    conditions = list(map(int, a.conditions.split(",")))
    margins, mask = outcome_labels(a, data, log)
    n_pool = len(data.pool)
    if a.method in ("elo", "blade_chest"):
        key = f"{name}@{a.observed_fraction:.0%}"
        if all(store.has(key, c) for c in conditions):
            return
        pred = fit_ratings(a, data, margins, mask, log)
        for c in conditions:
            if not store.has(key, c):
                store.add(key, c, pred)
        return

    keys = {k: f"{name}@k{k}" for k in map(int, a.budgets.split(","))}
    if all(store.has(key, c) for key in keys.values() for c in conditions):
        return
    encoder = train_encoder(data.records, data.train_rows, epochs=a.encoder_epochs, seed=a.train_seed,
                            device=a.device, log=log.info)  # fmt: skip
    train_records = {x: data.records[x][data.train_rows] for x in ("state", "action", "opp_action")}
    e_train = encode_all(encoder, train_records, a.device)
    readout = train_readout(e_train, margins, mask, steps=a.readout_steps, seed=a.train_seed, device=a.device,
                            log=log.info)  # fmt: skip
    e_pool = e_train[:n_pool]
    for k, key in keys.items():
        e_test = encode_all(encoder, sample_record(data.records, data.test_rows, k, a.subset_seed + k), a.device)
        with torch.no_grad():
            pred = torch.stack([readout(e[None].expand(n_pool, -1), e_pool) for e in e_test]).cpu()
        for c in conditions:
            if not store.has(key, c):
                store.add(key, c, pred)


def main() -> None:
    a = parse_args()
    log = setup()
    name = run_name(a)
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, observe_rules=a.observe_rules, device=a.device)
    truth = load_truth(a.truth, data.test, data.pool)
    store = ResultStore(a.out or f"results/hill/{name}.pt", truth, data.test_families, log.info)
    if a.method in PLAYING:
        play_readers(a, data, store, log)
    else:
        regress_outcomes(a, data, store, log)
    log.info("done")


if __name__ == "__main__":
    main()
