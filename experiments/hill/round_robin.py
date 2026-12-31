"""A round robin among the held-out strategies in which both sides are inferred (Figure 4c, Table 10).

Every entry of the 200 x 200 matrix among the held-out strategies is predicted by playing the policy
inferred from one strategy's record against the policy inferred from another's (the main table's records
and budget subsets), and compared with the round robin of the original strategies. No held-out strategy
ever played another to produce a prediction.

Stages, each resumable, with one file per matrix in --parts:

    truth       true margins: the mean of two halves of 16 random starts per ordered pair
    ceiling     the original strategies through the 8-start estimator of the predictions
    playread, cnp, anp, context_window, prompt_dt, bc, embed
                predicted matrices, both sides read (row i = the policy of strategy i in seat A)
    oneside     control: the inferred row policy against the original column strategy (seed 0)
    analyze     per-row accuracy, Hodge / Schur decomposition and the planted cycle -> --out

The estimator is the main table's: 8 random starts per entry, the row player in block order (batch row b
is strategy b % n), starts from a generator seeded 1000 + condition and drawn column after column.

    python experiments/hill/round_robin.py --stage truth
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from functools import partial

import numpy as np
import torch
from scipy.stats import spearmanr

from playread.baselines.bc import MLPPolicy, fit_bc
from playread.baselines.embedding import encode_all, train_encoder, train_readout
from playread.baselines.neural_process import ANP, CNP, ANPPolicy, CNPPolicy, anp_context
from playread.data.hill import Record, build_hill_data, population, sample_record
from playread.evaluation.decomposition import (
    ARCHETYPE_ORDER,
    PLANTED_CYCLE,
    archetype_blocks,
    archetype_plane,
    compare_decompositions,
    hodge,
    schur_blocks,
)
from playread.evaluation.metrics import bootstrap_ci, spearman
from playread.evaluation.round_robin import StackedMLPPolicy, off_diagonal, round_robin, row_metrics, truth_halves
from playread.models.context_window import ContextWindowPlayer, ContextWindowReader
from playread.models.playread import PlayRead, PlayReadPlayer, repeat_memory
from playread.models.prompt_dt import PromptDT, PromptDTPlayer
from playread.strategies.hill import ScriptedPolicy
from playread.training.memory_tuning import context_window_prompt
from playread.utils import setup

READERS = ("cnp", "anp", "playread", "context_window", "prompt_dt")
STAGES = ("truth", "ceiling", *READERS, "bc", "embed", "oneside", "analyze")
HALF = 16  # starts per half of the truth
TRUTH_SEEDS = {c: (9001 + c, 9101 + c) for c in range(9)}
PROMPT_SEED, ANP_CONTEXT_SEED = 4242, 123
# Every part reseeds the global generator from its name, budget and condition. The names in the seed are
# those of the released runs, so the released parts are reproduced exactly.
SEED_NAMES = {"playread": "ours", "context_window": "prefix", "prompt_dt": "promptdt"}
RECORD_KEYS = ("state", "action", "opp_action")

log = logging.getLogger(__name__).info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--seed", type=int, default=0, help="population, records and split")
    p.add_argument("--n_extra", type=int, default=4500, help="extra training strategies (embed stage)")
    p.add_argument("--train_seeds", default="0,1,2", help="training seeds of the population readers")
    p.add_argument("--budgets", default="1,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--subset_seed", type=int, default=7, help="budget subsets use subset_seed + k")
    p.add_argument("--smoke", type=int, default=0, help="play only the first N columns and save nothing")
    ck = p.add_argument_group("checkpoints ({seed} is filled in)")
    ck.add_argument(
        "--playread_checkpoint", default="checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.ckpt"
    )
    ck.add_argument("--cnp_checkpoint", default="checkpoints/hill/cnp_d512x3_x4500_dag_ts{seed}.ckpt")
    ck.add_argument("--anp_checkpoint", default="checkpoints/hill/anp_d256x2_x4500_dag_ts{seed}.ckpt")
    ck.add_argument(
        "--context_window_checkpoint",
        default="checkpoints/hill/context_window_d128_l6_x4500_ep300_dag2b0.5_ts{seed}.ckpt",
    )
    ck.add_argument("--prompt_dt_checkpoint", default="checkpoints/hill/prompt_mt_bc_d128_l6_x4500_ep300_ts{seed}.ckpt")
    ck.add_argument("--bc_choice", default="results/hill/bc_seed0.pt", help="steps and weight decay chosen per budget")
    ck.add_argument(
        "--embed_labels",
        default="results/hill/labels_x4500_seed0_M2.pt",
        help="margins of the training rows against the training strategies under the standard condition",
    )
    io = p.add_argument_group("io")
    io.add_argument("--parts", default="results/hill/round_robin_parts")
    io.add_argument("--out", default="results/hill/round_robin.pt")
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def part_seed(name: str, k: int, c: int) -> int:
    for reader, released in SEED_NAMES.items():
        name = name.replace(reader, released)
    return int(hashlib.md5(f"{name}|{k}|{c}".encode()).hexdigest()[:8], 16)


def tensor_hash(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def record_hash(rec: Record) -> str:
    return tensor_hash([rec[k] for k in RECORD_KEYS])


def checkpoint(pattern: str, seed: int) -> str:
    return pattern.format(seed=seed)


class Runner:
    """Shared state of the stages: settings, parts folder, records and the truth."""

    def __init__(self, a: argparse.Namespace):
        self.a, self.dev, self.parts = a, a.device, a.parts
        self.conditions = [int(x) for x in a.conditions.split(",")]
        self.budgets = [int(x) for x in a.budgets.split(",")]
        self.train_seeds = [int(x) for x in a.train_seeds.split(",")]
        self.M = a.n_starts
        os.makedirs(self.parts, exist_ok=True)

    def part_path(self, name: str, k: int, c: int) -> str:
        return f"{self.parts}/{name}_k{k}_c{c}.pt"

    def load_part(self, name: str, k: int, c: int) -> dict | None:
        p = self.part_path(name, k, c)
        return torch.load(p, weights_only=False) if os.path.exists(p) else None

    def has_parts(self, name: str) -> bool:
        return all(os.path.exists(self.part_path(name, k, c)) for k in self.budgets for c in self.conditions)

    def truth(self) -> dict[int, dict]:
        out = {}
        for c in self.conditions:
            path = f"{self.parts}/truth_c{c}.pt"
            if os.path.exists(path):
                out[c] = torch.load(path, weights_only=False)
        return out

    def records(self, n_extra: int = 0):
        """Data and the budget subsets of the test records, checked against the hashes earlier stages saved."""
        data = build_hill_data(seed=self.a.seed, n_extra=n_extra, device=self.dev)
        full = tensor_hash([data.records[k][data.test_rows] for k in (*RECORD_KEYS, "condition")])
        subs = {k: sample_record(data.records, data.test_rows, k, self.a.subset_seed + k) for k in self.budgets}
        hashes = dict(full_test_record=full, **{f"k{k}": record_hash(subs[k]) for k in self.budgets})
        path = f"{self.parts}/record_hashes.json"
        if self.a.smoke:
            return data, subs
        if os.path.exists(path):
            with open(path) as f:
                ref = json.load(f)
            differ = {key: (ref[key], h) for key, h in hashes.items() if key in ref and ref[key] != h}
            if differ:
                raise RuntimeError(f"records differ from the earlier stages' (saved, now): {differ}")
            log(f"records identical to the earlier stages': {hashes}")
            hashes = {**ref, **hashes}
        with open(path, "w") as f:
            json.dump(hashes, f)
        return data, subs

    def run_part(self, name: str, k: int, c: int, n: int, make_row, make_col, rec_hash: str, extra=None) -> None:
        path = self.part_path(name, k, c)
        if os.path.exists(path) and not self.a.smoke:
            log(f"{name} k{k} c{c}: exists, skipped")
            return
        torch.manual_seed(part_seed(name, k, c))
        t0 = time.time()
        P = round_robin(make_row, make_col, n, c, self.M, n_cols=self.a.smoke or None, device=self.dev)
        msg = f"{name} k{k} c{c}: {P.shape[1]} columns in {time.time() - t0:.0f}s, record hash {rec_hash}"
        if self.a.smoke:
            log(
                f"{msg} (smoke; first column mean {float(P[:, 0].mean()):+.3f}, "
                f"range [{float(P.min()):+.2f}, {float(P.max()):+.2f}])"
            )
            return
        torch.save(dict(P=P, rec_hash=rec_hash, M=self.M, k=k, c=c, secs=time.time() - t0, **(extra or {})), path)
        truth = self.truth()
        if c in truth:
            r = row_metrics(P.numpy(), truth[c]["T"].numpy())
            msg += (
                f" | per-row Spearman {np.nanmean(r['rho']):.3f}  MAE {r['mae'].mean():.3f}  "
                f"sign {np.nanmean(r['sign']):.3f}"
            )
        log(msg)


# ---------------------------------------------------------------------------------------------- players
def scripted_row(params: list[dict], copies: int, device) -> ScriptedPolicy:
    return ScriptedPolicy(params * copies, device)


def scripted_column(params: list[dict], device, j: int, batch_size: int) -> ScriptedPolicy:
    return ScriptedPolicy([params[j]] * batch_size, device)


def load(model: torch.nn.Module, path: str, device, freeze: bool = True) -> torch.nn.Module:
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    if freeze:
        model.requires_grad_(False)
    return model


def prompt_targets(model: PromptDT, rec: Record, device, chunk: int = 50) -> torch.Tensor:
    n = rec["state"].shape[0]
    return torch.cat([model.target_return(rec["state"][c0 : c0 + chunk].to(device)) for c0 in range(0, n, chunk)])


def reader_players(reader: str, model, rec: Record, k: int, M: int, device):
    """(make_row, make_col) of a reader's policies read from records rec of n strategies."""
    with torch.no_grad():
        if reader == "cnp":
            r = model.embed(rec["state"].flatten(1, 2).to(device), rec["action"].flatten(1, 2).to(device))
            r_rows = r.repeat(M, 1)
            return (lambda: CNPPolicy(model, r_rows)), (lambda j, B: CNPPolicy(model, r[j]))
        if reader == "anp":
            ctx = anp_context(model, rec["state"], rec["action"], 1024, seed=ANP_CONTEXT_SEED + k, device=device)
            return (lambda: ANPPolicy(model, ctx)), (
                lambda j, B: ANPPolicy(model, (ctx[0][j : j + 1], ctx[1][j : j + 1]))
            )
        if reader == "context_window":
            cache = context_window_prompt(model, rec, device, PROMPT_SEED + k)
            return (
                lambda: ContextWindowPlayer(model, cache, deterministic=False),
                lambda j, B: ContextWindowPlayer(model, [(a[j : j + 1], b[j : j + 1]) for a, b in cache], False),
            )
        if reader == "prompt_dt":
            cache = context_window_prompt(model, rec, device, PROMPT_SEED + k)
            target = prompt_targets(model, rec, device)
            return (
                lambda: PromptDTPlayer(model, cache, target),
                lambda j, B: PromptDTPlayer(model, [(a[j : j + 1], b[j : j + 1]) for a, b in cache], target[j : j + 1]),
            )
        key_parts, values = model.memory(*(rec[x].to(device) for x in RECORD_KEYS))
        memory_rows = repeat_memory((key_parts, values), M)

        def column(j: int, B: int) -> PlayReadPlayer:
            memory = ([p[j : j + 1].expand(B, -1, -1) for p in key_parts], values[j : j + 1].expand(B, -1, -1))
            return PlayReadPlayer(model, memory, deterministic=False)

        return (lambda: PlayReadPlayer(model, memory_rows, deterministic=False)), column


def build_reader(reader: str, a: argparse.Namespace, seed: int, device) -> torch.nn.Module:
    if reader == "cnp":
        return load(CNP(512, 3).to(device), checkpoint(a.cnp_checkpoint, seed), device)
    if reader == "anp":
        # Not frozen, as in the released runs: on a GPU, freezing changes the last bits of the ANP's attention.
        return load(ANP(256, 2).to(device), checkpoint(a.anp_checkpoint, seed), device, freeze=False)
    if reader == "context_window":
        model = ContextWindowReader(d=128, layers=6, heads=4, max_steps=1024).to(device)
        return load(model, checkpoint(a.context_window_checkpoint, seed), device)
    if reader == "prompt_dt":
        model = PromptDT(d=128, layers=6, heads=4, max_steps=1024, K=20, use_rtg=False).to(device)
        return load(model, checkpoint(a.prompt_dt_checkpoint, seed), device)
    model = PlayRead(keys="flat", window=1, d=128, dk=64, layers=4).to(device)
    return load(model, checkpoint(a.playread_checkpoint, seed), device)


def load_bc_nets(path: str, n: int, device) -> list:
    states = torch.load(path, map_location=device)
    nets = []
    for i in range(n):
        net = torch.nn.Sequential(
            torch.nn.Linear(15, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 2)
        ).to(device)
        net.load_state_dict(states[i])
        net.requires_grad_(False)
        nets.append(net)
    return nets


def bc_nets(run: Runner, rec: Record, k: int, steps: int, wd: float) -> list:
    """Per-strategy BC networks of budget k, fitted once and then loaded from the parts folder."""
    path = f"{run.parts}/bc_nets_k{k}.pt"
    n = rec["state"].shape[0]
    if os.path.exists(path) and not run.a.smoke:
        log(f"bc k{k}: loading {n} fitted networks")
        return load_bc_nets(path, n, run.dev)
    t0 = time.time()
    steps_fit = 20 if run.a.smoke else steps
    nets = [
        fit_bc(rec["state"][i], rec["action"][i], steps=steps_fit, weight_decay=wd, device=run.dev).net
        for i in range(n)
    ]
    log(f"bc k{k}: fitted {n} networks ({steps} steps, weight decay {wd}) in {time.time() - t0:.0f}s")
    if not run.a.smoke:
        torch.save([net.state_dict() for net in nets], path)
    return nets


# ---------------------------------------------------------------------------------------------- stages
def stage_truth(run: Runner) -> None:
    pop, _, test = population(seed=run.a.seed)
    ids = test[: run.a.smoke] if run.a.smoke else test
    for c in run.conditions:
        path = f"{run.parts}/truth_c{c}.pt"
        if os.path.exists(path) and not run.a.smoke:
            log(f"truth c{c}: exists")
            continue
        t0 = time.time()
        T, (a, b) = truth_halves(
            pop, ids, ids, c, TRUTH_SEEDS[c], n_starts=HALF, global_seeds=TRUTH_SEEDS[c], device=run.dev
        )
        rel = np.nanmean(spearman(off_diagonal(a), off_diagonal(b)))
        log(
            f"truth c{c}: {tuple(T.shape)} in {time.time() - t0:.0f}s; split-half ({HALF} vs {HALF} starts) per-row "
            f"Spearman {rel:.3f} -> Spearman-Brown reliability of the {2 * HALF}-start truth {2 * rel / (1 + rel):.3f}"
        )
        if not run.a.smoke:
            torch.save(
                dict(T=T, a=a, b=b, ids=ids, seeds=TRUTH_SEEDS[c], global_seeds=TRUTH_SEEDS[c], M=2 * HALF), path
            )


def stage_ceiling(run: Runner) -> None:
    pop, _, test = population(seed=run.a.seed)
    params = [pop[i]["params"] for i in test]
    for c in run.conditions:
        run.run_part(
            "ceiling",
            0,
            c,
            len(test),
            partial(scripted_row, params, run.M, run.dev),
            partial(scripted_column, params, run.dev),
            "true strategies",
        )


def stage_reader(run: Runner, reader: str) -> None:
    data, subs = run.records()
    n = len(data.test_rows)
    for seed in run.train_seeds:
        name = f"{reader}_ts{seed}"
        if run.has_parts(name) and not run.a.smoke:
            log(f"{name}: all parts exist")
            continue
        model = build_reader(reader, run.a, seed, run.dev)
        log(f"{name}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
        for k in run.budgets:
            make_row, make_col = reader_players(reader, model, subs[k], k, run.M, run.dev)
            for c in run.conditions:
                run.run_part(name, k, c, n, make_row, make_col, record_hash(subs[k]))


def stage_bc(run: Runner) -> None:
    data, subs = run.records()
    n = len(data.test_rows)
    choice = torch.load(run.a.bc_choice, weights_only=False)
    for k in run.budgets:
        cell = choice[f"bc-fair@k{k}"][4]
        steps, wd = int(cell["steps"]), float(cell["wd"])
        if all(os.path.exists(run.part_path("bc", k, c)) for c in run.conditions) and not run.a.smoke:
            log(f"bc k{k}: all parts exist")
            continue
        nets = bc_nets(run, subs[k], k, steps, wd)
        for c in run.conditions:
            run.run_part(
                "bc",
                k,
                c,
                n,
                partial(StackedMLPPolicy, nets),
                lambda j, B, nets=nets: MLPPolicy(nets[j]),
                record_hash(subs[k]),
                extra=dict(steps=steps, wd=wd),
            )


def stage_embed(run: Runner) -> None:
    if run.has_parts("embed") and not run.a.smoke:
        log("embed: all parts exist")
        return
    data, subs = run.records(n_extra=run.a.n_extra)
    nt = len(data.test_rows)
    labels = torch.load(run.a.embed_labels)
    if tuple(labels.shape) != (len(data.train_rows), len(data.train)):
        raise ValueError(f"labels of shape {tuple(labels.shape)}: expected training rows x training strategies")
    encoder = train_encoder(data.records, data.train_rows, epochs=60, device=run.dev, log=log)
    e_train = encode_all(encoder, {key: data.records[key][data.train_rows] for key in RECORD_KEYS}, run.dev)
    mask = torch.ones_like(labels)
    diagonal = torch.arange(labels.shape[1])
    mask[diagonal, diagonal] = 0.0
    readout = train_readout(e_train, labels, mask, device=run.dev, log=log)
    truth = run.truth()
    for k in run.budgets:
        h = record_hash(subs[k])
        e_test = encode_all(encoder, subs[k], run.dev)
        with torch.no_grad():
            P = torch.stack([readout(e_test[t][None].expand(nt, -1), e_test) for t in range(nt)]).cpu()
        log(f"embed k{k}: antisymmetric by construction, max |P + P^T| {float((P + P.T).abs().max()):.1e}")
        if run.a.smoke:
            continue
        for c in run.conditions:  # labels exist only under the standard condition, so every condition gets one matrix
            torch.save(
                dict(P=P, rec_hash=h, k=k, c=c, note="no play; readout on standard-condition labels"),
                run.part_path("embed", k, c),
            )
            if c in truth:
                r = row_metrics(P.numpy(), truth[c]["T"].numpy())
                log(
                    f"embed k{k} c{c}: record hash {h} | per-row Spearman {np.nanmean(r['rho']):.3f}  "
                    f"MAE {r['mae'].mean():.3f}  sign {np.nanmean(r['sign']):.3f}"
                )


def stage_oneside(run: Runner) -> None:
    data, subs = run.records()
    n = len(data.test_rows)
    params = [data.population[i]["params"] for i in data.test]
    true_column = partial(scripted_column, params, run.dev)
    for method in ("cnp_ts0", "anp_ts0", "playread_ts0", "bc"):
        name = f"oneside_{method}"
        for k in run.budgets:
            if all(os.path.exists(run.part_path(name, k, c)) for c in run.conditions) and not run.a.smoke:
                continue
            rec = subs[k]
            if method == "bc":
                nets = load_bc_nets(f"{run.parts}/bc_nets_k{k}.pt", n, run.dev)  # from the bc stage
                make_row = partial(StackedMLPPolicy, nets)
            else:
                reader = method.removesuffix("_ts0")
                make_row, _ = reader_players(reader, build_reader(reader, run.a, 0, run.dev), rec, k, run.M, run.dev)
            for c in run.conditions:
                run.run_part(name, k, c, n, make_row, true_column, record_hash(rec))


GROUPS = (
    ("ceiling (true strategies, M=8)", ["ceiling"], "ceiling"),
    ("PlayRead + II (3 seeds)", "playread", "seeds"),
    ("CNP reader + II (3 seeds)", "cnp", "seeds"),
    ("ANP reader + II (3 seeds)", "anp", "seeds"),
    ("Prompt-DT, published (3 seeds)", "prompt_dt", "seeds"),
    ("context reader, our recipe (3 seeds)", "context_window", "seeds"),
    ("BC per strategy", ["bc"], "budgets"),
    ("embed + pairwise readout", ["embed"], "budgets"),
    ("one side read: PlayRead ts0 vs true", ["oneside_playread_ts0"], "budgets"),
    ("one side read: CNP ts0 vs true", ["oneside_cnp_ts0"], "budgets"),
    ("one side read: ANP ts0 vs true", ["oneside_anp_ts0"], "budgets"),
    ("one side read: BC vs true", ["oneside_bc"], "budgets"),
)


def stage_analyze(run: Runner) -> None:
    pop, _, test = population(seed=run.a.seed)
    n, M, conds = len(test), run.M, run.conditions
    arch = np.array([pop[i]["archetype"] for i in test])
    fam = np.array([pop[i]["archetype"] if pop[i]["family"] == "static" else pop[i]["family"] for i in test])
    truth = {c: torch.load(f"{run.parts}/truth_c{c}.pt", weights_only=False) for c in conds}
    out = dict(
        test=test,
        archetype=arch,
        family=fam,
        M=M,
        truth={c: {q: truth[c][q] for q in ("T", "a", "b", "seeds")} for c in conds},
    )
    if os.path.exists(f"{run.parts}/record_hashes.json"):
        with open(f"{run.parts}/record_hashes.json") as f:
            out["record_hashes"] = json.load(f)
    groups = []
    for label, names, kind in GROUPS:
        if kind == "seeds":
            groups.append((label, [f"{names}_ts{s}" for s in run.train_seeds], run.budgets))
        else:
            groups.append((label, names, [0] if kind == "ceiling" else run.budgets))

    log("=" * 150)
    log(
        f"Round robin among the {n} held-out strategies; truth = {2 * HALF} starts per ordered pair; "
        f"predictions = M={M} starts"
    )
    for c in conds:
        T, a, b = (truth[c][q].numpy().astype(float) for q in ("T", "a", "b"))
        rel = np.nanmean(spearman(off_diagonal(a), off_diagonal(b)))
        iu = np.triu_indices(n, 1)
        S, K = (T + T.T) / 2, (T - T.T) / 2
        var32 = (a - b) ** 2 / 4  # unbiased per-entry variance of the 32-start mean
        exp_rms = float(np.sqrt(((var32 + var32.T)[iu] / 4).mean()))
        rms = float(np.sqrt((S[iu] ** 2).mean()))
        pair_sums, diag = (T + T.T)[iu], np.diag(T)
        rho_anti = float(spearmanr(T[iu], -T.T[iu])[0])
        A_ = dict(
            rms_sym=rms,
            exp_rms=exp_rms,
            sym_over_anti=float(np.linalg.norm(S[iu]) / np.linalg.norm(K[iu])),
            mean_pair_sum=float(pair_sums.mean()),
            se_pair_sum=float(pair_sums.std() / np.sqrt(len(pair_sums))),
            diag_mean=float(diag.mean()),
            diag_se=float(diag.std() / np.sqrt(n)),
            rho_Tij_minusTji=rho_anti,
            split_half_rho=float(rel),
            reliability=float(2 * rel / (1 + rel)),
        )
        out.setdefault("antisymmetry", {})[c] = A_
        log(
            f"TRUTH c{c}: split-half (16 vs 16) per-row Spearman {rel:.3f} -> reliability {A_['reliability']:.3f}.  "
            f"ANTISYMMETRY: RMS of (T+T^T)/2 over pairs {rms:.4f} vs {exp_rms:.4f} expected from Monte Carlo noise "
            f"alone (ratio {rms / exp_rms:.2f}); ||sym|| / ||antisym|| {A_['sym_over_anti']:.3f}; mean T_ij + T_ji "
            f"{A_['mean_pair_sum']:+.4f} +- {A_['se_pair_sum']:.4f}; diagonal (self-play) mean {A_['diag_mean']:+.4f} "
            f"+- {A_['diag_se']:.4f}; Spearman(T_ij, -T_ji) {rho_anti:.3f}"
        )

    rows_tab, hashes_seen = {}, {}
    for label, names, budgets in groups:
        for k in budgets:
            for c in conds:
                parts = [run.load_part(nm, k, c) for nm in names]
                if any(p is None for p in parts):
                    continue
                for nm, p in zip(names, parts):
                    if "rec_hash" in p and p["rec_hash"] != "true strategies":
                        hashes_seen.setdefault(k, {})[nm] = p["rec_hash"]
                Tm = truth[c]["T"].numpy()
                ms = [row_metrics(p["P"].numpy(), Tm) for p in parts]
                ms_anti = None
                if parts[0]["P"].shape[1] == n:
                    ms_anti = [row_metrics((p["P"].numpy() - p["P"].numpy().T) / 2, (Tm - Tm.T) / 2) for p in parts]
                rho = np.nanmean([m["rho"] for m in ms], 0)
                mean, ci = bootstrap_ci(rho)
                rows_tab[(label, k, c)] = dict(
                    rho=mean,
                    ci=ci,
                    rho_rows=rho,
                    mae=float(np.mean([m["mae"].mean() for m in ms])),
                    sign=float(np.mean([np.nanmean(m["sign"]) for m in ms])),
                    per_seed=[float(np.nanmean(m["rho"])) for m in ms],
                    rho_anti=float(np.mean([np.nanmean(m["rho"]) for m in ms_anti])) if ms_anti else np.nan,
                    by_family={f: float(np.nanmean(rho[fam == f])) for f in sorted(set(fam))},
                )
    out["rows"] = rows_tab
    for k, hs in hashes_seen.items():  # every method read the same record tensors
        ref = out.get("record_hashes", {}).get(f"k{k}")
        if len(set(hs.values())) != 1 or (ref is not None and ref != next(iter(hs.values()))):
            raise RuntimeError(f"record hashes differ at k={k}: {hs}")
        log(
            f"EQUAL FOOTING k={k}: all {len(hs)} predicted matrices were read from records with hash "
            f"{next(iter(hs.values()))} ({', '.join(sorted(hs))})"
        )

    log("-" * 150)
    log(
        "TABLE A: per-row accuracy, raw matrices (row i = player A, 199 opponents), vs the 32-start truth. Spearman is "
        "the mean over rows [95% bootstrap CI over rows]; seeds are averaged per row first; (per-seed means); 'anti' "
        "= the same Spearman on antisymmetrized P and T"
    )
    for label, _, budgets in groups:
        for k in budgets:
            cells = []
            for c in conds:
                r = rows_tab.get((label, k, c))
                if r is None:
                    cells.append("n/a")
                    continue
                cell = (
                    f"c{c}: {r['rho']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] MAE {r['mae']:.3f} "
                    f"sign {r['sign']:.3f} anti {r['rho_anti']:.3f}"
                )
                if len(r["per_seed"]) > 1:
                    cell += f" ({', '.join(f'{x:.3f}' for x in r['per_seed'])})"
                cells.append(cell)
            log(f"  {label:<38s} k={k:<2d} | " + " | ".join(cells))
    log("  ratings (Elo, Blade-Chest): not applicable, no held-out strategy has any recorded outcome here")
    for c in conds:
        r = rows_tab.get(("PlayRead + II (3 seeds)", 18, c))
        if r:
            log(
                f"  PlayRead k=18 c{c} per-row Spearman by family: "
                + "  ".join(f"{f} {v:.3f}" for f, v in r["by_family"].items())
            )

    log("-" * 150)
    log(
        "TABLE B: Hodge / Schur decomposition of antisymmetrized matrices (X - X^T)/2. trans / cyc = share of squared "
        "Frobenius norm in the transitive part and in the cyclic remainder; disc1 = share of the leading disc game; "
        "s1, s2 = leading singular values of the cyclic part; r-Spearman = Spearman between predicted and true "
        "ratings; plane = principal-angle cosines between predicted and true leading cyclic planes and their mean "
        "squared cosine; disc-cos and cyc-cos = Frobenius cosines of the leading disc games and of the cyclic parts"
    )
    dec, dtruth = {}, {}
    for c in conds:
        T, a, b = (truth[c][q].numpy().astype(float) for q in ("T", "a", "b"))
        dt = hodge((T - T.T) / 2)
        dtruth[c] = dt
        sh = compare_decompositions(hodge((a - a.T) / 2), hodge((b - b.T) / 2))
        dec[("truth", 0, c)] = d = dict(
            trans=dt["trans"],
            cyc=dt["cyc"],
            disc_share=dt["disc_share"],
            sv=dt["sv"][[0, 2, 4]],
            cross=dt["cross"],
            split_half=sh,
            schur_top=schur_blocks(dt["C"])[:3],
            arch_plane=[archetype_plane(dt["planes"][p]["Z"], arch) for p in range(3)],
            arch_blocks=archetype_blocks((T - T.T) / 2, arch),
            r=dt["r"],
            Z1=dt["planes"][0]["Z"],
        )
        log(
            f"  TRUTH c{c}: trans {d['trans']:.3f}  cyc {d['cyc']:.3f}  (G.C cross term {d['cross']:.1e})  "
            f"disc1 {d['disc_share'][0]:.3f}  disc2 {d['disc_share'][1]:.3f}  disc3 {d['disc_share'][2]:.3f}  "
            f"s1/s2/s3 {d['sv'][0]:.3f}/{d['sv'][1]:.3f}/{d['sv'][2]:.3f} (real Schur blocks "
            f"{', '.join(f'{x:.3f}' for x in d['schur_top'])}); split halves (16 vs 16 starts) agree: "
            f"r-Spearman {sh['rating_spearman']:.3f}, plane cos {np.round(sh['plane_cos'], 3).tolist()} "
            f"corr {sh['plane_corr']:.3f}, "
            f"disc-cos {sh['disc1_cos']:.3f}, cyc-cos {sh['cyclic_cos']:.3f}"
        )
    for label, names, budgets in groups:
        for k in budgets:
            for c in conds:
                parts = [run.load_part(nm, k, c) for nm in names]
                if any(p is None for p in parts) or parts[0]["P"].shape[1] != n:
                    continue
                per = []
                for p in parts:
                    X = p["P"].numpy().astype(float)
                    dp = hodge((X - X.T) / 2)
                    per.append(
                        dict(
                            trans=dp["trans"],
                            cyc=dp["cyc"],
                            disc_share=dp["disc_share"],
                            sv=dp["sv"][[0, 2, 4]],
                            cmp=compare_decompositions(dp, dtruth[c]),
                            arch_plane=[archetype_plane(dp["planes"][q]["Z"], arch) for q in range(3)],
                            arch_blocks=archetype_blocks((X - X.T) / 2, arch),
                            r=dp["r"],
                        )
                    )
                dec[(label, k, c)] = per
                log(f"  {label:<38s} k={k:<2d} c{c}: " + _decomposition_summary(per))
    out["decomposition"] = dec

    log("-" * 150)
    log(
        "TABLE C: the planted cycle (pusher > camper, orbiter > pusher, camper > orbiter). blocks = mean "
        "antisymmetrized margin between archetypes for the planted pairs; plane p = archetype means in the p-th "
        "disc-game plane: angles of orbiter / pusher relative to camper (the planted orientation puts orbiter at "
        "+120 and pusher at +240), 'RPS' = all three planted wins hold in that plane, and the share of the plane's "
        "energy in archetype means"
    )
    for c in conds:
        d = dec[("truth", 0, c)]
        log(
            f"  TRUTH c{c}: blocks {_blocks(d['arch_blocks'])} | "
            + " | ".join(f"plane {q + 1}: {_plane(d['arch_plane'][q])}" for q in range(3))
        )
    for label, _, budgets in groups:
        for k in budgets:
            for c in conds:
                per = dec.get((label, k, c))
                if per is None:
                    continue
                n_rps = [sum(x["arch_plane"][q]["planted"] for x in per) for q in range(3)]
                angles = per[0]["arch_plane"][0]["angle_rel_camper"]
                log(
                    f"  {label:<38s} k={k:<2d} c{c}: blocks {_blocks(np.mean([x['arch_blocks'] for x in per], 0))} | "
                    f"plane 1 ({angles['orbiter']:.0f}/{angles['pusher']:.0f} seed0) RPS in {n_rps[0]}/{len(per)} | "
                    f"plane 2 RPS in {n_rps[1]}/{len(per)} | plane 3 RPS in {n_rps[2]}/{len(per)} | arch-share plane 1 "
                    f"{np.mean([x['arch_plane'][0]['between_share'] for x in per]):.2f}"
                )
    os.makedirs(os.path.dirname(run.a.out) or ".", exist_ok=True)
    torch.save(out, run.a.out)
    log(f"saved {run.a.out}")


def _decomposition_summary(per: list[dict]) -> str:
    def mean(f) -> float:
        return float(np.mean([f(x) for x in per]))

    def spread(f) -> str:
        return "" if len(per) == 1 else f" ({min(f(x) for x in per):.3f}-{max(f(x) for x in per):.3f})"

    def rating(x):
        return x["cmp"]["rating_spearman"]

    def plane(x):
        return x["cmp"]["plane_corr"]

    plane_cos = np.round(np.mean([x["cmp"]["plane_cos"] for x in per], 0), 3).tolist()
    return (
        f"trans {mean(lambda x: x['trans']):.3f}  cyc {mean(lambda x: x['cyc']):.3f}  "
        f"disc1 {mean(lambda x: x['disc_share'][0]):.3f}  s1/s2 {mean(lambda x: x['sv'][0]):.3f}/"
        f"{mean(lambda x: x['sv'][1]):.3f} | r-Spearman {mean(rating):.3f}{spread(rating)}  plane cos {plane_cos} "
        f"corr {mean(plane):.3f}{spread(plane)}  planes1+2 corr {mean(lambda x: x['cmp']['plane12_corr']):.3f}  "
        f"disc-cos {mean(lambda x: x['cmp']['disc1_cos']):.3f}  cyc-cos {mean(lambda x: x['cmp']['cyclic_cos']):.3f}"
    )


def _blocks(B: np.ndarray) -> str:
    return " ".join(f"{w}>{l} {B[ARCHETYPE_ORDER.index(w), ARCHETYPE_ORDER.index(l)]:+.3f}" for w, l in PLANTED_CYCLE)


def _plane(ap: dict) -> str:
    return (
        f"orb {ap['angle_rel_camper']['orbiter']:5.1f} push {ap['angle_rel_camper']['pusher']:5.1f} "
        f"{'RPS' if ap['planted'] else 'no '} arch-share {ap['between_share']:.2f}"
    )


def main() -> None:
    a = parse_args()
    setup()
    run = Runner(a)
    if a.stage == "truth":
        stage_truth(run)
    elif a.stage == "ceiling":
        stage_ceiling(run)
    elif a.stage in READERS:
        stage_reader(run, a.stage)
    elif a.stage == "bc":
        stage_bc(run)
    elif a.stage == "embed":
        stage_embed(run)
    elif a.stage == "oneside":
        stage_oneside(run)
    else:
        stage_analyze(run)
    log(f"stage done: {a.stage}")


if __name__ == "__main__":
    main()
