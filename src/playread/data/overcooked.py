"""Overcooked data, training and evaluation pipeline.

Per layout, `build_layout_data` assembles the strategies (PPO checkpoints and human proxies), their split,
the records, the training targets, the truth tables and the outcome labels of the embedding baseline.
`load_data` joins the layouts into one global strategy index, where a strategy's layout is its condition.

Every reader is trained by `train_reader` on the same data: each batch holds 32 training strategies (any
layouts), a record of k in {1, 2, 4, 8} of their probe games, and 6 of their 8 games against training
partners, cropped to C steps around PlayRead's receptive field so that every reader sees the same steps.
Every 4 epochs the interactive-imitation set is rebuilt: each training strategy plays 2 games against random
training partners of its layout, driven by a beta mixture of the reader and the strategy itself (beta falls
from 1 to 0 over the first half of training) and labelled by the strategy's action distribution.

`predict_scores` reads each held-out strategy from k recorded games and plays the read policy against every
pool partner; `tune_memory` optionally fits PlayRead's memory values to the record first.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import Tensor, nn

from playread.games.overcooked.env import LAYOUTS, N_ACTIONS, N_FEATURES, Overcooked, rollout
from playread.models.overcooked import OutcomeEmbedding, PlayReadNet, soft_cross_entropy
from playread.strategies.overcooked import BankPolicy, PolicyBank, actor_states, play_pairs, train_bc

logger = logging.getLogger(__name__)

LAYOUTS_USED = ("cramped_room", "asymmetric_advantages", "coordination_ring", "forced_coordination")
RECEPTIVE = 4 * 31  # PlayRead's receptive field; it sets the training crops of every reader
COMPETENT = 20.0  # self-play score of a competent PPO checkpoint
RECORD_KEYS = ("feat", "own", "partner")


# --------------------------------------------------------------------------------------------- building
def build_layout_data(
    layout: str,
    ppo_paths: Sequence[str],
    proxies_path: str,
    device: torch.device | str,
    n_truth_games: int = 32,
    n_labels: int = 128,
    n_label_games: int = 4,
) -> dict:
    """Strategies, split, records, targets, truth and labels of one layout.

    Strategies are PPO self-play checkpoints (ppo_paths: seeds 0-7, then 8-23) and human proxies.
    "Competent" (self-play score >= 20 at that checkpoint) is used only to draw test, pool, probes and
    validation strategies:

    - train: PPO seeds 0-15 (every checkpoint) and the proxies of role "train";
    - test: 100 competent checkpoints of seeds 16-19 and the 100 proxies of role "test";
    - pool: 50 competent checkpoints of seeds 20-22 and the 50 proxies of role "pool";
    - probes: a strong final and a weaker checkpoint of seed 23 and the 2 proxies of role "probe";
    - val: 30 competent PPO checkpoints and 30 proxies (of 2 humans or more) drawn from train, used only to
      choose baseline variants.

    Records: every train, test and pool strategy at seat 0 with each probe, 2 games per probe. Targets: every
    train strategy, 8 games, each with its own random training partner. Truth: test x pool, twice
    n_truth_games independent games (the second set gives the estimator ceiling). Validation truth: val x
    pool, 16 games. Prior: 200 random train strategies x pool, 8 games. Labels: every train strategy x
    n_labels random training partners, mean of n_label_games games.
    """
    lid = LAYOUTS.index(layout)
    rng = np.random.default_rng(1000 + lid)
    gen = torch.Generator(device=device).manual_seed(2000 + lid)

    strats, states = [], []
    for path in ppo_paths:
        ppo = torch.load(path, weights_only=False)
        assert ppo.get("done"), path
        last = max(ppo["ckpts"])
        for it, ckpt_states in sorted(ppo["ckpts"].items()):
            for i, st in enumerate(ckpt_states):
                spec = ppo["specs"][i]
                strats.append(
                    {
                        "kind": "ppo",
                        "seed": spec["seed"],
                        "ent": spec["ent"],
                        "shape": spec["shape_iters"],
                        "ckpt": it,
                        "final": it == last,
                        "sp": float(ppo["curve"][it - 1, i]),
                        "stuck": False,
                    }
                )
                states.append(st)
    proxies = torch.load(proxies_path, weights_only=False)
    for meta, st in zip(proxies["meta"], proxies["states"]):
        keys = ("role", "size", "humans", "trajs", "seed", "sp")
        strats.append({"kind": "bc", **{k: meta[k] for k in keys}, "stuck": True})
        states.append(st)
    states = actor_states(states)

    def where(f: Callable[[dict], bool]) -> list[int]:
        return [i for i, s in enumerate(strats) if f(s)]

    def ppo_seeds(lo: int, hi: int, competent: bool) -> list[int]:
        return where(lambda s: s["kind"] == "ppo" and lo <= s["seed"] <= hi and (not competent or s["sp"] >= COMPETENT))

    def proxies_of(role: str) -> list[int]:
        return where(lambda s: s["kind"] == "bc" and s["role"] == role)

    def draw(candidates: list[int], n: int) -> list[int]:
        return [int(x) for x in rng.choice(candidates, n, replace=False)]

    train = where(lambda s: (s["kind"] == "ppo" and s["seed"] <= 15) or (s["kind"] == "bc" and s["role"] == "train"))
    test_ppo = ppo_seeds(16, 19, competent=True)
    test = draw(test_ppo, min(100, len(test_ppo))) + proxies_of("test")
    pool_ppo = ppo_seeds(20, 22, competent=True)
    pool = draw(pool_ppo, min(50, len(pool_ppo))) + proxies_of("pool")

    def seed23(ent: float) -> list[int]:
        return where(lambda s: s["kind"] == "ppo" and s["seed"] == 23 and s["ent"] == ent and s["shape"] == 120)

    strong = max(seed23(0.01), key=lambda i: strats[i]["sp"])
    weak_competent = [i for i in seed23(0.05) if strats[i]["sp"] >= COMPETENT]
    if weak_competent:
        weak = sorted(weak_competent, key=lambda i: strats[i]["ckpt"])[len(weak_competent) // 3]
    else:
        weak = max(seed23(0.05), key=lambda i: strats[i]["sp"])
    probes = [strong, weak] + proxies_of("probe")
    val = draw([i for i in train if strats[i]["kind"] == "ppo" and strats[i]["sp"] >= COMPETENT], 30)
    val += draw([i for i in train if strats[i]["kind"] == "bc" and strats[i]["size"] >= 2], 30)
    _check_disjoint(strats, {"train": train, "test": test, "pool": pool, "probes": probes}, val)
    n_ppo = {
        k: sum(strats[i]["kind"] == "ppo" for i in v) for k, v in {"train": train, "test": test, "pool": pool}.items()
    }
    logger.info(
        f"{layout}: {len(strats)} strategies; train {len(train)} (ppo {n_ppo['train']}), test {len(test)} "
        f"(ppo {n_ppo['test']} of {len(test_ppo)} competent), pool {len(pool)} (ppo {n_ppo['pool']}), "
        f"probes {probes} (sp {[round(strats[i]['sp']) for i in probes]}), val {len(val)}"
    )

    bank = PolicyBank.from_states(states, device)
    stuck = torch.tensor([s["stuck"] for s in strats], device=device)

    def play(a, b, n_games, record=False, chunk=65536):
        return play_pairs(layout, bank, stuck, a, b, n_games, device, record=record, generator=gen, chunk=chunk)

    who = train + test + pool
    rec = {k: [] for k in RECORD_KEYS}
    for p in probes:
        _, r = play(torch.tensor(who), torch.full((len(who),), p), 2, record=True, chunk=4096)
        for key, rkey in zip(RECORD_KEYS, ("feat", "action", "partner")):
            rec[key].append(r[rkey])
    rec = {k: torch.cat(v, 1) for k, v in rec.items()}  # [n, 8, T, .], probe-major
    logger.info(f"records {tuple(rec['feat'].shape)}")

    tgt, tgt_partner = {k: [] for k in RECORD_KEYS}, []
    for _ in range(8):
        partners = torch.tensor(rng.choice(train, len(train)))
        _, r = play(torch.tensor(train), partners, 1, record=True, chunk=4096)
        for key, rkey in zip(RECORD_KEYS, ("feat", "action", "partner")):
            tgt[key].append(r[rkey])
        tgt_partner.append(partners)
    tgt = {k: torch.cat(v, 1) for k, v in tgt.items()}
    logger.info(f"targets {tuple(tgt['feat'].shape)}")

    def grid(rows_a, rows_b):
        return torch.tensor(rows_a).repeat_interleave(len(rows_b)), torch.tensor(rows_b).repeat(len(rows_a))

    a, b = grid(test, pool)
    truth = play(a, b, n_truth_games).to(torch.int16).view(len(test), len(pool), n_truth_games)
    truth2 = play(a, b, n_truth_games).to(torch.int16).view(len(test), len(pool), n_truth_games)
    a, b = grid(val, pool)
    val_truth = play(a, b, 16).to(torch.int16).view(len(val), len(pool), 16)
    prior_rows = draw(train, 200)
    a, b = grid(prior_rows, pool)
    prior = play(a, b, 8).float().mean(1).view(len(prior_rows), len(pool))
    logger.info(f"truth {tuple(truth.shape)} mean {float(truth.float().mean()):.1f}; prior {tuple(prior.shape)}")
    lab_i = torch.tensor(train).repeat_interleave(n_labels)
    lab_j = torch.tensor(rng.choice(train, len(lab_i)))
    lab_y = play(lab_i, lab_j, n_label_games).float().mean(1)
    logger.info(f"labels {len(lab_y)} pairs x {n_label_games} games, mean {float(lab_y.mean()):.1f}")
    return {
        "layout": layout,
        "strats": strats,
        "states": states,
        "train": train,
        "test": test,
        "pool": pool,
        "probes": probes,
        "val": val,
        "who": who,
        "rec": rec,
        "tgt": tgt,
        "tgt_partner": torch.stack(tgt_partner, 1),
        "truth": truth,
        "truth2": truth2,
        "val_truth": val_truth,
        "prior_rows": prior_rows,
        "prior": prior,
        "lab_i": lab_i,
        "lab_j": lab_j,
        "lab_y": lab_y,
        "sp_min": COMPETENT,
    }


def _check_disjoint(strats: list[dict], splits: dict[str, list[int]], val: list[int]) -> None:
    """Splits share no strategy, no PPO seed and, for proxies, no human trajectory and no human."""
    sets = {k: set(v) for k, v in splits.items()}
    names = sorted(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not (sets[a] & sets[b]), (a, b)
    assert set(val) <= sets["train"] and len(splits["probes"]) == 4 and len(sets["probes"]) == 4
    seeds = {k: {strats[i]["seed"] for i in v if strats[i]["kind"] == "ppo"} for k, v in sets.items()}
    assert not (seeds["train"] & (seeds["test"] | seeds["pool"] | seeds["probes"]))
    assert not (seeds["test"] & (seeds["pool"] | seeds["probes"])) and not (seeds["pool"] & seeds["probes"])

    def proxy_items(names_: list[str], field: str) -> set:
        return {
            tuple(x) if field == "trajs" else x
            for k in names_
            for i in sets[k]
            if strats[i]["kind"] == "bc"
            for x in strats[i][field]
        }

    for field in ("trajs", "humans"):
        shared = proxy_items(["test"], field) & proxy_items(["train", "pool", "probes"], field)
        assert not shared, f"a test proxy shares {field} with another split"


# --------------------------------------------------------------------------------------------- loading
@dataclass
class LayoutSplit:
    """Global strategy ids and evaluation tables of one layout."""

    train: list[int]
    test: list[int]
    pool: list[int]
    probes: list[int]
    val: list[int]
    truth: Tensor  # [test, pool, games]
    truth2: Tensor  # independent games, for the estimator ceiling
    val_truth: Tensor  # [val, pool, games]
    prior: Tensor  # [200 train strategies, pool]
    label_i: Tensor  # outcome labels of the embedding baseline: strategy i with partner j scores label_y
    label_j: Tensor
    label_y: Tensor


@dataclass
class OvercookedData:
    layouts: list[str]
    strategies: list[dict]
    layout_of: Tensor  # [N] layout index of every strategy
    bank: PolicyBank  # every strategy's policy
    stuck: Tensor  # [N] unstuck rule on
    records: dict[str, Tensor]  # feat [n, R, T, F], own, partner [n, R, T]
    targets: dict[str, Tensor]  # the same for the training strategies' games with training partners
    record_row: Tensor  # [N] row of a strategy in records (-1 if none)
    target_row: Tensor  # [N] row of a strategy in targets (-1 if none)
    train: list[int]
    splits: dict[str, LayoutSplit]

    @property
    def horizon(self) -> int:
        return self.records["own"].shape[2]

    @property
    def record_games(self) -> int:
        return self.records["own"].shape[1]

    def record(self, gids: Tensor, games: Tensor, device: torch.device | str) -> tuple[Tensor, Tensor, Tensor]:
        rows = self.record_row[gids]
        return tuple(self.records[key][rows][:, games].to(device) for key in RECORD_KEYS)


def load_data(data_dir: str, layouts: Sequence[str], device: torch.device | str) -> OvercookedData:
    """Join the per-layout files data_<layout>.pt into one global strategy index."""
    strats, states, splits = [], [], {}
    rec, tgt = {k: [] for k in RECORD_KEYS}, {k: [] for k in RECORD_KEYS}
    rec_gid, tgt_gid = [], []
    for layout in layouts:
        d = torch.load(os.path.join(data_dir, f"data_{layout}.pt"), weights_only=False)
        offset = len(strats)
        strats += [dict(s, layout=layout) for s in d["strats"]]
        states += d["states"]

        def ids(v, offset=offset):
            return [offset + int(i) for i in v]

        for key in RECORD_KEYS:
            rec[key].append(d["rec"][key])
            tgt[key].append(d["tgt"][key])
        rec_gid += ids(d["who"])
        tgt_gid += ids(d["train"])
        splits[layout] = LayoutSplit(
            train=ids(d["train"]),
            test=ids(d["test"]),
            pool=ids(d["pool"]),
            probes=ids(d["probes"]),
            val=ids(d["val"]),
            truth=d["truth"].float(),
            truth2=d["truth2"].float(),
            val_truth=d["val_truth"].float(),
            prior=d["prior"],
            label_i=torch.tensor(ids(d["lab_i"].tolist())),
            label_j=torch.tensor(ids(d["lab_j"].tolist())),
            label_y=d["lab_y"],
        )
        logger.info(
            f"loaded {layout}: {len(d['strats'])} strategies, train {len(d['train'])}, "
            f"test {len(d['test'])}, pool {len(d['pool'])}"
        )
    N = len(strats)
    record_row = torch.full((N,), -1, dtype=torch.long)
    record_row[torch.tensor(rec_gid)] = torch.arange(len(rec_gid))
    target_row = torch.full((N,), -1, dtype=torch.long)
    target_row[torch.tensor(tgt_gid)] = torch.arange(len(tgt_gid))
    return OvercookedData(
        layouts=list(layouts),
        strategies=strats,
        layout_of=torch.tensor([LAYOUTS.index(s["layout"]) for s in strats]),
        bank=PolicyBank.from_states(states, device),
        stuck=torch.tensor([s["stuck"] for s in strats], device=device),
        records={k: torch.cat(v) for k, v in rec.items()},
        targets={k: torch.cat(v) for k, v in tgt.items()},
        record_row=record_row,
        target_row=target_row,
        train=[i for layout in layouts for i in splits[layout].train],
        splits=splits,
    )


def record_subset(data: OvercookedData, gids: Sequence[int], k: int, seed: int) -> dict[str, Tensor]:
    """k recorded games of each strategy: k of the 4 probes in random order, one of the 2 games with each
    (all 8 games when k = 8)."""
    R, n_probes = data.record_games, 4
    per_probe = R // n_probes
    rng = np.random.default_rng(seed)
    rows = data.record_row[torch.as_tensor(gids)]
    assert bool((rows >= 0).all())
    if k >= R:
        idx = torch.arange(R).repeat(len(gids), 1)
    else:
        idx = torch.tensor(
            [[int(p) * per_probe + int(rng.integers(per_probe)) for p in rng.permutation(n_probes)[:k]] for _ in gids]
        )
    return {key: torch.stack([data.records[key][int(r)][idx[i]] for i, r in enumerate(rows)]) for key in RECORD_KEYS}


# --------------------------------------------------------------------------------------------- training
def crop_window(
    T: int, receptive: int, C: int, generator: torch.Generator, p_start: float = 0.15
) -> tuple[int, Tensor]:
    """A crop start and the mask of positions trained in it: all positions if the crop starts at 0, else those
    whose receptive field lies inside the crop."""
    if float(torch.rand(1, generator=generator)) < p_start:
        t0 = 0
    else:
        t0 = int(torch.randint(1, T - C + 1, (1,), generator=generator))
    mask = torch.ones(C) if t0 == 0 else (torch.arange(C) >= receptive).float()
    return t0, mask


def interactive_set(
    reader: nn.Module,
    data: OvercookedData,
    beta: float,
    n_games: int,
    g: torch.Generator,
    gd: torch.Generator,
    device: torch.device | str,
    chunk: int = 512,
    record_sizes: Sequence[int] = (1, 2, 4, 8),
) -> dict[str, Tensor]:
    """Interactive-imitation games of every training strategy [n_train, n_games, T, .] on the CPU, with the
    strategy's action distributions as labels and `pos` mapping a strategy id to its row."""
    feats, owns, partners, labels, order = [], [], [], [], []
    reader.eval()
    for layout in data.layouts:
        env = Overcooked(layout, device)
        train = torch.tensor(data.splits[layout].train)
        for c0 in range(0, len(train), chunk):
            sel = train[c0 : c0 + chunk]
            n = len(sel)
            k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
            games = torch.randperm(data.record_games, generator=g)[:k]
            lay = data.layout_of[sel].to(device)
            with torch.no_grad():
                context = reader.context(*data.record(sel, games, device), lay, generator=g)
                rows = sel.to(device).repeat_interleave(n_games)
                true = BankPolicy(data.bank, rows, data.stuck[rows], group=n_games)
                player = reader.player(context, lay, n_games, true_policy=true, beta=beta, generator=gd)
                partner = train[torch.randint(len(train), (n * n_games,), generator=g)].to(device)
                players = (player, BankPolicy(data.bank, partner, data.stuck[partner]))
                _, r = rollout(env, players, n * n_games, generator=gd, record=True, seat0_half=True)
            feats.append(r["feat"].view(n, n_games, -1, N_FEATURES).cpu())
            owns.append(r["action"][:, :, 0].view(n, n_games, -1).to(torch.uint8).cpu())
            partners.append(r["action"][:, :, 1].view(n, n_games, -1).to(torch.uint8).cpu())
            labels.append(torch.stack(player.labels, 1).view(n, n_games, -1, N_ACTIONS).half().cpu())
            order.append(sel)
    order = torch.cat(order)
    pos = torch.full((len(data.strategies),), -1, dtype=torch.long)
    pos[order] = torch.arange(len(order))
    reader.train()
    return {
        "feat": torch.cat(feats),
        "own": torch.cat(owns),
        "partner": torch.cat(partners),
        "label": torch.cat(labels),
        "pos": pos,
    }


def train_reader(
    reader: nn.Module,
    data: OvercookedData,
    device: torch.device | str,
    epochs: int = 200,
    batch: int = 32,
    n_targets: int = 6,
    lr: float = 3e-4,
    record_sizes: Sequence[int] = (1, 2, 4, 8),
    interactive: bool = True,
    n_interactive: int = 2,
    beta_frac: float = 0.5,
    interactive_every: int = 4,
    seed: int = 0,
    checkpoint: str | None = None,
    interactive_chunk: int = 512,
) -> nn.Module:
    """The training loop of the module docstring. With a checkpoint path, the state (with the optimizer and
    the generators) is saved to <checkpoint>.partial every 10 epochs and training resumes from it."""
    reader.to(device)
    opt = torch.optim.AdamW(reader.parameters(), lr=lr, weight_decay=0.01)
    rows = torch.tensor(data.train)
    nb = (len(rows) + batch - 1) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb, pct_start=0.05)
    C, start = RECEPTIVE + 64, 0
    g = torch.Generator().manual_seed(seed)
    gd = torch.Generator(device=device).manual_seed(seed + 1)
    partial = f"{checkpoint}.partial" if checkpoint else None
    if partial and os.path.exists(partial):
        state = torch.load(partial, weights_only=False)
        reader.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        g.set_state(state["g"])
        gd.set_state(state["gd"])
        start = state["epoch"] + 1
        logger.info(f"resumed at epoch {start}")
    imitation, t_start = None, time.time()
    n_tgt_games = data.targets["own"].shape[1]
    for ep in range(start, epochs):
        reader.train()
        if interactive and (imitation is None or ep % interactive_every == 0):
            beta = max(0.0, 1.0 - ep / max(1.0, beta_frac * epochs))
            imitation = interactive_set(
                reader, data, beta, n_interactive, g, gd, device, chunk=interactive_chunk, record_sizes=record_sizes
            )
        perm = torch.randperm(len(rows), generator=g)
        total = total_interactive = 0.0
        for b0 in range(0, len(rows), batch):
            sel = rows[perm[b0 : b0 + batch]]
            lay = data.layout_of[sel].to(device)
            k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
            games = torch.randperm(data.record_games, generator=g)[:k]
            tgt_games = torch.randperm(n_tgt_games, generator=g)[:n_targets]
            tr = data.target_row[sel]
            context = reader.context(*data.record(sel, games, device), lay, generator=g)
            t0, mask = crop_window(data.horizon, RECEPTIVE, C, g)
            mask = mask.to(device)
            tgt = [data.targets[key][tr][:, tgt_games].to(device) for key in RECORD_KEYS]
            logits = reader.logits(context, *tgt, lay, t0=t0, C=C)
            y = data.targets["own"][tr][:, tgt_games, t0 : t0 + C].to(device).long()
            ce = F.cross_entropy(logits.reshape(-1, N_ACTIONS), y.reshape(-1), reduction="none").view(*y.shape)
            loss = (ce * mask).sum() / (mask.sum() * y.shape[0] * y.shape[1])
            total += float(loss)
            if imitation is not None:
                p = imitation["pos"][sel]
                episodes = [imitation[key][p].to(device) for key in RECORD_KEYS]
                logits = reader.logits(context, *episodes, lay, t0=t0, C=C)
                label = imitation["label"][p][:, :, t0 : t0 + C].to(device).float()
                interactive_loss = soft_cross_entropy(logits, label, mask.expand(*label.shape[:-1]))
                loss = loss + interactive_loss
                total_interactive += float(interactive_loss)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            msg = f"epoch {ep}: target CE {total / nb:.4f}"
            if interactive:
                msg += f"  interactive CE {total_interactive / nb:.4f} (beta {beta:.2f})"
            logger.info(f"{msg}  {time.time() - t_start:.0f}s")
        if partial and (ep % 10 == 9 or ep == epochs - 1):
            state = {
                "model": reader.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
                "g": g.get_state(),
                "gd": gd.get_state(),
            }
            torch.save(state, partial)
    reader.eval()
    if checkpoint:
        torch.save(reader.state_dict(), checkpoint)
    return reader


# --------------------------------------------------------------------------------------------- prediction
@dataclass(frozen=True)
class MemoryTuning:
    """Fit PlayRead's memory values to the record before playing.

    With one recorded game (or a block of `block` steps of one game) hidden from the memory, the values are
    trained by Adam so that the reader predicts the strategy's actions in it. Keys and every weight stay
    fixed. stride sets the spacing of the memory's moments; trust_region > 0 bounds every value's move to
    that fraction of its norm.
    """

    steps: int = 0
    lr: float = 0.0
    stride: int = 5
    block: int = 0
    trust_region: float = 0.0


def tune_memory(
    net: PlayReadNet,
    record: tuple[Tensor, Tensor, Tensor],
    layout: Tensor,
    tuning: MemoryTuning,
    seed: int,
    chunk: int = 8,
) -> tuple[Tensor, Tensor]:
    """record: feat, own, partner [n, R, T, .] on the device -> memory (keys, tuned values)."""
    feat, own, partner = record
    n, R, T = own.shape
    device = feat.device
    with torch.no_grad():
        k, v0 = net.memory(feat, own, partner, layout, stride=tuning.stride)
    if tuning.steps <= 0 or (R < 2 and tuning.block <= 0):
        return k, v0
    n_moments = v0.shape[1] // R
    game_of = torch.arange(R, device=device).repeat_interleave(n_moments)
    anchor = torch.arange(net.window, T - net.lookahead + 1, tuning.stride, device=device).repeat(R)
    v = v0.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=tuning.lr)
    g = torch.Generator().manual_seed(seed)
    with torch.enable_grad():
        for _ in range(tuning.steps):
            t = int(torch.randint(R, (1,), generator=g))
            if tuning.block > 0:
                b0 = int(torch.randint(0, T - tuning.block + 1, (1,), generator=g))
                b1 = b0 + tuning.block
                # moments whose windows overlap the hidden block
                hidden = (game_of == t) & (anchor >= b0 - net.lookahead + 1) & (anchor <= b1 - 1 + net.window)
            else:
                b0, b1 = 0, T
                hidden = game_of == t
            keep = (~hidden).nonzero(as_tuple=True)[0]
            opt.zero_grad()
            for c0 in range(0, n, chunk):
                sl = slice(c0, min(n, c0 + chunk))
                episode = (feat[sl, t : t + 1], own[sl, t : t + 1], partner[sl, t : t + 1])
                logits = net((k[sl][:, keep], v[sl][:, keep]), *episode, layout[sl])[..., b0:b1, :]
                target = own[sl, t : t + 1, b0:b1].reshape(-1).long()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target) * (sl.stop - sl.start) / n
                loss.backward()
            opt.step()
            if tuning.trust_region > 0:
                with torch.no_grad():
                    delta = v - v0
                    limit = tuning.trust_region * v0.norm(dim=-1, keepdim=True)
                    v.copy_(v0 + delta * (limit / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(max=1.0))
    return k, v.detach()


def predict_scores(
    reader: nn.Module,
    data: OvercookedData,
    layout: str,
    strategies: Sequence[int],
    k: int,
    n_games: int,
    device: torch.device | str,
    seed: int = 0,
    rows_per_chunk: int = 16384,
    tuning: MemoryTuning | None = None,
) -> Tensor:
    """Each strategy read from k recorded games and played at seat 0 against every pool partner of the
    layout, n_games games each -> mean scores [n_strategies, n_pool]. With `tuning`, PlayRead's memory is
    fitted to the record first."""
    lid = LAYOUTS.index(layout)
    pool = data.splits[layout].pool
    P, G = len(pool), len(pool) * n_games
    env = Overcooked(layout, device)
    sub = record_subset(data, strategies, k, seed=7 + 100 * k + lid)
    gd = torch.Generator(device=device).manual_seed(seed * 1000 + 11 * k + lid)
    gc = torch.Generator().manual_seed(123 + k)
    per_chunk = max(1, rows_per_chunk // G)
    out = []
    for c0 in range(0, len(strategies), per_chunk):
        sl = slice(c0, min(len(strategies), c0 + per_chunk))
        m = sl.stop - sl.start
        lay = torch.full((m,), lid, device=device)
        record = tuple(sub[key][sl].to(device) for key in RECORD_KEYS)
        if tuning is None:
            with torch.no_grad():
                context = reader.context(*record, lay, generator=gc)
        else:
            context = tune_memory(reader.net, record, lay, tuning, seed)
        with torch.no_grad():
            player = reader.player(context, lay, G, generator=gd)
            partner = torch.tensor(pool, device=device).repeat_interleave(n_games).repeat(m)
            players = (player, BankPolicy(data.bank, partner, data.stuck[partner], group=n_games))
            score = rollout(env, players, m * G, generator=gd)
        out.append(score.view(m, P, n_games).float().mean(-1).cpu())
    return torch.cat(out)


# --------------------------------------------------------------------------------------------- cloning
BC_VARIANTS = {
    "val-es": {"steps": 3000, "select": "val"},
    "ep25": {"epochs": 25},
    "ep50": {"epochs": 50},
    "ep100": {"epochs": 100},
    "ep200": {"epochs": 200},
}


def fit_clones(
    data: OvercookedData, layout: str, gids: Sequence[int], k: int, variant: str, seed: int = 0
) -> list[dict]:
    """One BC policy per strategy (the proxies' own MLP 64 x 64) fitted on its k-game record, the subsets
    every reader reads -> actor states."""
    sub = record_subset(data, gids, k, seed=7 + 100 * k + LAYOUTS.index(layout))
    obs = [sub["feat"][i].reshape(-1, N_FEATURES).float() for i in range(len(gids))]
    act = [sub["own"][i].reshape(-1).long() for i in range(len(gids))]
    seeds = [1000 * seed + i for i in range(len(gids))]
    bank, _ = train_bc(obs, act, seeds=seeds, device=data.bank.aW1.device, **BC_VARIANTS[variant])
    return actor_states([bank.agent_state(i) for i in range(len(gids))])


def play_clones(
    data: OvercookedData, layout: str, clones: list[dict], unstuck: bool, n_games: int, seed: int = 0, tag: int = 0
) -> Tensor:
    """Clones at seat 0 against every pool partner of the layout -> mean scores [n_clones, n_pool]."""
    pool = data.splits[layout].pool
    device, n = data.bank.aW1.device, len(clones)
    bank_state = {key: v for key, v in data.bank.state_dict().items() if key != "scale"}
    pool_states = [{key: v[i].detach().cpu() for key, v in bank_state.items()} for i in pool]
    joint = PolicyBank.from_states(clones + pool_states, device)
    stuck = torch.cat(
        [
            torch.full((n,), bool(unstuck), dtype=torch.bool, device=device),
            data.stuck[torch.tensor(pool, device=device)],
        ]
    )
    seat0 = torch.arange(n).repeat_interleave(len(pool))
    seat1 = (torch.arange(len(pool)) + n).repeat(n)
    gd = torch.Generator(device=device).manual_seed(seed * 1000 + 17 * tag + LAYOUTS.index(layout))
    scores = play_pairs(layout, joint, stuck, seat0, seat1, n_games, device, generator=gd, chunk=65536)
    return scores.float().mean(1).view(n, len(pool))


# --------------------------------------------------------------------------------------------- embedding
def train_outcome_embedding(
    model: OutcomeEmbedding,
    data: OvercookedData,
    device: torch.device | str,
    epochs: int = 12,
    batch: int = 64,
    seed: int = 0,
) -> OutcomeEmbedding:
    """End to end on the outcome labels: the strategy's record holds k in {1, 2, 4, 8} probe games, the
    partner's all 8; MSE on the team score / 20."""
    splits = [data.splits[layout] for layout in data.layouts]
    lab_i = torch.cat([s.label_i for s in splits])
    lab_j = torch.cat([s.label_j for s in splits])
    lab_y = torch.cat([s.label_y for s in splits]) / 20.0
    all_games = torch.arange(data.record_games)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    nb = (len(lab_y) + batch - 1) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=epochs * nb, pct_start=0.05)
    for ep in range(epochs):
        perm = torch.randperm(len(lab_y), generator=g)
        total = 0.0
        for b0 in range(0, len(perm), batch):
            b = perm[b0 : b0 + batch]
            i, j = lab_i[b], lab_j[b]
            lay = data.layout_of[i].to(device)
            k = int((1, 2, 4, 8)[int(torch.randint(4, (1,), generator=g))])
            games = torch.randperm(data.record_games, generator=g)[:k]
            e_i = model.embed(*data.record(i, games, device), lay)
            e_j = model.embed(*data.record(j, all_games, device), lay)
            loss = F.mse_loss(model.readout(e_i, e_j, lay), lab_y[b].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
        logger.info(f"epoch {ep}: mse (soups^2) {total / nb:.4f}")
    return model


@torch.no_grad()
def predict_outcome_embedding(
    model: OutcomeEmbedding, data: OvercookedData, layout: str, k: int, device: torch.device | str, chunk: int = 64
) -> Tensor:
    """Held-out strategies read from k recorded games, pool partners from all theirs -> scores [n_test, n_pool]."""
    split, lid = data.splits[layout], LAYOUTS.index(layout)
    sub = record_subset(data, split.test, k, seed=7 + 100 * k + lid)
    e_test = torch.cat(
        [
            model.embed(*(sub[key][c : c + chunk].to(device) for key in RECORD_KEYS),
                        torch.full((len(sub["own"][c : c + chunk]),), lid, device=device))
            for c in range(0, len(split.test), chunk)
        ]
    )  # fmt: skip
    pool, all_games = torch.tensor(split.pool), torch.arange(data.record_games)
    e_pool = torch.cat(
        [
            model.embed(*data.record(pool[c : c + chunk], all_games, device),
                        torch.full((len(pool[c : c + chunk]),), lid, device=device))
            for c in range(0, len(pool), chunk)
        ]
    )  # fmt: skip
    n, P = len(e_test), len(e_pool)
    pred = model.readout(
        e_test[:, None].expand(n, P, -1).reshape(n * P, -1),
        e_pool[None].expand(n, P, -1).reshape(n * P, -1),
        torch.full((n * P,), lid, device=device),
    )
    return pred.view(n, P) * 20.0


# --------------------------------------------------------------------------------------------- metrics
def spearman_rows(pred: Tensor, truth: Tensor) -> np.ndarray:
    """Spearman correlation (ties averaged) of each row; NaN where a row has no spread."""
    out = []
    for a, b in zip(pred, truth):
        if float(b.std()) < 1e-9 or float(a.std()) < 1e-9:
            out.append(np.nan)
        else:
            out.append(spearmanr(a.numpy(), b.numpy()).correlation)
    return np.array(out)


def double_center(x: Tensor) -> Tensor:
    """Remove the row and column main effects."""
    return x - x.mean(0, keepdim=True) - x.mean(1, keepdim=True) + x.mean()


def score_metrics(pred: Tensor, truth: Tensor) -> dict[str, np.ndarray]:
    """Per held-out strategy: Spearman across partners, absolute error in soups, and the Spearman of the
    interaction (both tables double-centred)."""
    return {
        "rho": spearman_rows(pred, truth),
        "mae": ((pred - truth).abs().mean(1) / 20.0).numpy(),
        "inter": spearman_rows(double_center(pred), double_center(truth)),
    }
