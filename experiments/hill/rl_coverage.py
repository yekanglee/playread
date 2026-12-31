"""Does coverage help? The training population gains 270 PPO agents and the 90 test agents are read again.
Table 12.

Every population-trained reader is fine-tuned from its own checkpoint on the expanded population with its
original objective and the same interactive imitation (agents label where they drive), the same optimizer,
rows per epoch and epochs. The number of epochs is chosen on 30 validation agents under trained conditions.
Outcome methods get the same coverage: the embedding with a readout is retrained with the new agents'
records and labeled matches, and Blade-Chest gets their rows. The test agents enter no training or choice.

Stages (finetune, control and evaluate runs are independent):
    finetune   --method KIND --ts SEED: checkpoints and validation at the --grid epochs
    control    --ts SEED: PlayRead fine-tuned the same way on scripted rows only
    select     one number of epochs for every reader, best mean validation score over all runs
    evaluate   --method KIND --ts SEED (KIND playread-control for the control): the chosen checkpoint on the
               test agents and on the scripted test strategies
    outcome    embedding with a readout, and Blade-Chest, with the expanded population
    report     tables

    python experiments/hill/rl_coverage.py --stage finetune --method playread --ts 0
"""

from __future__ import annotations

import argparse
import hashlib
import os

import numpy as np
import torch

from playread.baselines.embedding import encode_all, train_encoder, train_readout
from playread.data.hill import build_hill_data, matchups, sample_record
from playread.evaluation.metrics import bootstrap_ci, spearman
from playread.evaluation.results import ResultStore, load_truth
from playread.games.hill import STANDARD_CONDITION
from playread.rl.agents import load_agents
from playread.rl.finetune import finetune_reader
from playread.rl.outcomes import blade_chest_new_rows, label_mask, readout_table
from playread.rl.ppo import AgentPolicy
from playread.rl.protocol import MixedPopulation, matchup_table
from playread.rl.readers import CHECKPOINTS, READERS, SEEDS, load_reader, play_reader, record_hash
from playread.utils import setup

VAL_CONDITIONS = (4, 7)
VAL_BUDGETS = (1, 18)
KEYS = ("state", "action", "opp_action")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["finetune", "control", "select", "evaluate", "outcome", "report"])
    p.add_argument("--method", default="playread")
    p.add_argument("--ts", type=int, default=0)
    p.add_argument("--grid", default="0,20,40,60", help="epochs at which checkpoints are saved and validated")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--copies", type=int, default=2, help="interactive matches per strategy and batch")
    p.add_argument("--enc_epochs", type=int, default=60)
    p.add_argument("--readout_steps", type=int, default=5000)
    p.add_argument("--bc_steps", type=int, default=8000, help="Blade-Chest fitting steps")
    p.add_argument("--budgets", default="1,18")
    p.add_argument("--conditions", default="4,8")
    p.add_argument("--n_starts", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="population")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--checkpoint", action="append", default=[], metavar="KIND=PATTERN",
                   help="original checkpoint pattern of a reader, {seed} for the training seed")  # fmt: skip
    p.add_argument("--test_agents", default="results/hill/rl_test")
    p.add_argument("--train_agents", default="results/hill/rl_train")
    p.add_argument("--evaluate_results", default="results/hill/rl_evaluate.pt",
                   help="rl_evaluate.py results of the original readers on the test agents")  # fmt: skip
    p.add_argument("--truth", default="results/hill/truth32.pt", help="truth of the scripted test strategies")
    p.add_argument("--labels", default="results/hill/labels_x4500_seed0_M2.pt")
    p.add_argument("--dir", default="results/hill/rl_coverage")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class Setup:
    """Population, test agents and training agents shared by the stages."""

    def __init__(self, a: argparse.Namespace, log):
        dev = self.device = a.device
        self.data = data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
        self.pool = [data.population[i]["params"] for i in data.pool]
        self.test_bank, self.test_recipes, _ = load_agents(f"{a.test_agents}/agents.pt", dev)
        n_test = len(self.test_recipes)
        rec = torch.load(f"{a.test_agents}/records.pt", weights_only=False)
        self.test_truth = torch.load(f"{a.test_agents}/truth32.pt", weights_only=False)["truth"]
        self.test_subs = {k: sample_record(rec, list(range(n_test)), k, 7 + k) for k in (1, 6, 18)}
        self.hashes = {k: record_hash(s) for k, s in self.test_subs.items()}
        if os.path.exists(a.evaluate_results):
            stored = torch.load(a.evaluate_results, weights_only=False).get("record_hashes", {})
            if any(stored.get(k, h) != h for k, h in self.hashes.items()):
                raise RuntimeError("the test records differ from those of rl_evaluate.py")
        self.bank, self.recipes, _ = load_agents(f"{a.train_agents}/agents.pt", dev)
        self.agent_data = torch.load(f"{a.train_agents}/data.pt", weights_only=False)
        log.info("%d test agents, %d new agents (%d validation)", n_test, len(self.recipes),
                 len(self.agent_data["validation"]))  # fmt: skip


def original_checkpoint(a: argparse.Namespace, kind: str, ts: int) -> str:
    return dict(CHECKPOINTS, **dict(x.split("=", 1) for x in a.checkpoint))[kind].format(seed=ts)


def train_stage(a, s: Setup, log, control: bool) -> None:
    data, D, dev = s.data, s.agent_data, s.device
    n_scripted = data.records["state"].shape[0]
    records = {k: torch.cat([data.records[k], D["records"][k]]) for k in KEYS}
    targets = {k: torch.cat([data.targets[k], D["targets"][k]]) for k in KEYS}
    rl_rows = [n_scripted + i for i in D["train"]]
    val_rows = [n_scripted + i for i in D["validation"]]
    population = MixedPopulation([data.population[i]["params"] for i in data.ids], s.bank, dev)
    rotation = np.random.default_rng(2410).permutation(data.train_rows)  # the same for every reader and seed
    n_rl, grid = len(rl_rows), [int(x) for x in a.grid.split(",")]

    def epoch_rows(epoch: int) -> list[int]:  # every new training agent once, as many scripted rows
        start = (epoch - 1) * n_rl
        return rl_rows + [int(rotation[(start + j) % len(rotation)]) for j in range(n_rl)]

    def control_rows(epoch: int) -> list[int]:  # the same number of rows, scripted only
        start = (epoch - 1) * 2 * n_rl
        return [int(rotation[(start + j) % len(rotation)]) for j in range(2 * n_rl)]

    schedule = np.array([epoch_rows(ep) for ep in range(1, max(grid) + 1)])
    data_sha = (record_hash({k: D["records"][k][D["train"]] for k in KEYS}),
                record_hash({k: D["targets"][k][D["train"]] for k in KEYS}),
                hashlib.sha256(schedule.tobytes()).hexdigest())  # fmt: skip
    log.info("training data: %d scripted + %d agent rows; agent records %s, targets %s, schedule %s",
             len(data.train_rows), n_rl, *(h[:16] for h in data_sha))  # fmt: skip
    val_subs = {k: sample_record(records, val_rows, k, 7 + k) for k in VAL_BUDGETS}

    def validate(kind: str, model) -> dict:
        out = {}
        was_training = model.training
        model.eval()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if str(dev).startswith("cuda") else []):
            for k in VAL_BUDGETS:
                for c in VAL_CONDITIONS:
                    torch.manual_seed(9000 + 10 * k + c)
                    pred = play_reader(kind, model, val_subs[k], k, s.pool, c, a.n_starts, dev)
                    out[(k, c)] = spearman(pred.numpy(), D["val_truth"][c].numpy())
        model.train(was_training)
        return out

    def line(v: dict) -> str:
        cells = "  ".join(f"k{k}/c{c} {np.nanmean(x):.3f}" for (k, c), x in v.items())
        return f"{cells}  mean {np.mean([np.nanmean(x) for x in v.values()]):.3f}"

    kind, ts = ("playread" if control else a.method), a.ts
    model = load_reader(kind, original_checkpoint(a, kind, ts), dev)
    if control:

        def on_epoch(m, ep):
            if ep in grid:
                torch.save(m.state_dict(), f"{a.dir}/control_playread_ts{ts}_ep{ep}.ckpt")
    else:
        vpath = f"{a.dir}/val_{kind}_ts{ts}.pt"
        V = {"data_sha": data_sha, 0: validate(kind, model)}
        log.info("%s ts%d epoch 0 (original): validation %s", kind, ts, line(V[0]))
        torch.save(V, vpath)

        def on_epoch(m, ep):
            if ep in grid:
                torch.save(m.state_dict(), f"{a.dir}/finetune_{kind}_ts{ts}_ep{ep}.ckpt")
                V[ep] = validate(kind, m)
                torch.save(V, vpath)
                log.info("%s ts%d epoch %d: validation %s", kind, ts, ep, line(V[ep]))

    finetune_reader(kind, model, records, targets, control_rows if control else epoch_rows, population,
                    data.train_rows, epochs=max(grid), seed=100 + ts, device=dev, on_epoch=on_epoch, lr=a.lr,
                    copies=a.copies, log=log.info)  # fmt: skip
    log.info("%s %s ts%d done", "control" if control else "finetune", kind, ts)


def select_stage(a, log) -> None:
    grid = [int(x) for x in a.grid.split(",")]
    runs = [(k, t) for k in READERS for t in SEEDS[k] if os.path.exists(f"{a.dir}/val_{k}_ts{t}.pt")]
    V = {r: torch.load(f"{a.dir}/val_{r[0]}_ts{r[1]}.pt", weights_only=False) for r in runs}
    if not all(set(grid) <= set(v) for v in V.values()):
        raise RuntimeError("a fine-tuning run has not finished")

    def score(v: dict, ep: int) -> float:
        return float(np.mean([np.nanmean(x) for x in v[ep].values()]))

    table = {ep: np.mean([score(V[r], ep) for r in runs]) for ep in grid}
    for kind in READERS:
        rs = [r for r in runs if r[0] == kind]
        if rs:
            log.info("validation %14s (%d seeds): %s", kind, len(rs),
                     "  ".join(f"ep{ep} {np.mean([score(V[r], ep) for r in rs]):.3f}" for ep in grid))  # fmt: skip
    epochs = max(grid, key=lambda ep: (round(table[ep], 6), -ep))
    log.info("validation, all runs: %s -> %d epochs for every reader",
             "  ".join(f"ep{ep} {table[ep]:.3f}" for ep in grid), epochs)  # fmt: skip
    per_run = {r: {ep: score(V[r], ep) for ep in grid} for r in runs}
    torch.save(dict(epochs=epochs, table=table, runs=runs, per_run=per_run), f"{a.dir}/choice.pt")


def evaluate_stage(a, s: Setup, log) -> None:
    epochs = torch.load(f"{a.dir}/choice.pt", weights_only=False)["epochs"]
    kind, ts = a.method, a.ts
    base = "playread" if kind == "playread-control" else kind
    if epochs == 0:
        path = original_checkpoint(a, base, ts)
    elif kind == "playread-control":
        path = f"{a.dir}/control_playread_ts{ts}_ep{epochs}.ckpt"
    else:
        path = f"{a.dir}/finetune_{kind}_ts{ts}_ep{epochs}.ckpt"
    model = load_reader(base, path, s.device)
    log.info("evaluating %s ts%d: %s", kind, ts, path)
    data, M = s.data, a.n_starts
    agents = ResultStore(f"{a.dir}/eval_agents_{kind}_ts{ts}.pt", s.test_truth,
                         np.array([r.kind for r in s.test_recipes]), log.info)  # fmt: skip
    scripted = ResultStore(f"{a.dir}/eval_scripted_{kind}_ts{ts}.pt", load_truth(a.truth, data.test, data.pool),
                           data.test_families, log.info)  # fmt: skip
    name = f"{kind}_ts{ts}"
    for k in map(int, a.budgets.split(",")):
        sub_scripted = sample_record(data.records, data.test_rows, k, 7 + k)
        for store, sub, base_seed in ((agents, s.test_subs[k], 24000), (scripted, sub_scripted, 25000)):
            for c in map(int, a.conditions.split(",")):
                if not store.has(f"{name}@k{k}", c):
                    torch.manual_seed(base_seed + 100 * ts + 10 * k + c)
                    store.add(f"{name}@k{k}", c, play_reader(base, model, sub, k, s.pool, c, M, s.device))
    log.info("evaluate %s ts%d done", kind, ts)


def outcome_stage(a, s: Setup, log) -> None:
    data, D, dev = s.data, s.agent_data, s.device
    n_scripted = data.records["state"].shape[0]
    records = {k: torch.cat([data.records[k], D["records"][k]]) for k in KEYS}
    train_rows = data.train_rows + [n_scripted + i for i in D["train"]]
    label_path = f"{a.train_agents}/labels_M2.pt"
    if not os.path.exists(label_path):  # the new agents against the 500 original training strategies, as the labels
        torch.manual_seed(24005)
        train = D["train"]
        new = matchup_table(lambda rows: AgentPolicy(s.bank, torch.tensor([train[r] for r in rows], device=dev)),
                            len(train), [data.population[j]["params"] for j in data.train], STANDARD_CONDITION, 2,
                            seed=24005, device=dev, chunk=8192)  # fmt: skip
        torch.save(new, label_path)
    labels = torch.load(a.labels)
    expanded = torch.cat([labels, torch.load(label_path)])
    mask = label_mask(expanded)
    log.info("labels: scripted %s + new agents -> %s, %d labeled pairs", tuple(labels.shape), tuple(expanded.shape),
             int(mask.sum()))  # fmt: skip
    conditions = [int(x) for x in a.conditions.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    recipes = np.array([r.kind for r in s.test_recipes])
    agents = ResultStore(f"{a.dir}/outcome_agents.pt", s.test_truth, recipes, log.info)
    scripted = ResultStore(f"{a.dir}/outcome_scripted.pt", load_truth(a.truth, data.test, data.pool),
                           data.test_families, log.info)  # fmt: skip
    if not all(agents.has(f"embed@k{k}", c) for k in budgets for c in conditions):
        encoder = train_encoder(records, train_rows, epochs=a.enc_epochs, device=dev, log=log.info)
        embeddings = encode_all(encoder, {k: records[k][train_rows] for k in KEYS}, dev)
        readout = train_readout(embeddings, expanded, mask, steps=a.readout_steps, device=dev, log=log.info)
        n_pool = len(s.pool)
        for k in budgets:
            pred_agents = readout_table(readout, encode_all(encoder, s.test_subs[k], dev), embeddings[:n_pool])
            sub = sample_record(data.records, data.test_rows, k, 7 + k)
            pred_scripted = readout_table(readout, encode_all(encoder, sub, dev), embeddings[:n_pool])
            for c in conditions:
                agents.add(f"embed@k{k}", c, pred_agents)
                scripted.add(f"embed@k{k}", c, pred_scripted)
    if not agents.has("blade_chest", conditions[0]):
        n_test = len(s.test_recipes)
        torch.manual_seed(77)
        observed = matchup_table(lambda rows: AgentPolicy(s.test_bank, torch.tensor(rows, device=dev)), n_test, s.pool,
                                 STANDARD_CONDITION, 2, seed=77, device=dev)  # fmt: skip
        if a.bc_steps == 8000 and os.path.exists(a.evaluate_results):  # the original fit reproduces rl_evaluate.py
            ref = torch.load(a.evaluate_results, weights_only=False)["blade_chest"][conditions[0]]["pred"]
            again = blade_chest_new_rows(labels, label_mask(labels), observed, device=dev)
            log.info("original-population Blade-Chest vs rl_evaluate.py: max |difference| %.2e",
                     float((again - ref).abs().max()))  # fmt: skip
        pred_agents = blade_chest_new_rows(expanded, mask, observed, steps=a.bc_steps, device=dev)
        observed_scripted = matchups(data.population, data.test, data.pool, STANDARD_CONDITION, 2, seed=a.seed + 77,
                                     device=dev)  # fmt: skip
        pred_scripted = blade_chest_new_rows(expanded, mask, observed_scripted, steps=a.bc_steps, device=dev)
        for c in conditions:
            agents.add("blade_chest", c, pred_agents)
            scripted.add("blade_chest", c, pred_scripted)
    log.info("outcome done")


def report_stage(a, s: Setup, log) -> None:
    choice = torch.load(f"{a.dir}/choice.pt", weights_only=False)
    log.info("fine-tuning epochs chosen on validation: %d (%s)", choice["epochs"],
             "  ".join(f"ep{ep} {v:.3f}" for ep, v in choice["table"].items()))  # fmt: skip
    shas = {r: torch.load(f"{a.dir}/val_{r[0]}_ts{r[1]}.pt", weights_only=False)["data_sha"] for r in choice["runs"]}
    same = len(set(shas.values())) == 1
    log.info("every fine-tuning run used the same agent records, targets and schedule: %s", same)

    def load(path: str) -> dict:
        return torch.load(path, weights_only=False) if os.path.exists(path) else {}

    original = load(a.evaluate_results)
    outcome = {"agents": load(f"{a.dir}/outcome_agents.pt"), "scripted": load(f"{a.dir}/outcome_scripted.pt")}
    cells = [(k, c) for k in map(int, a.budgets.split(",")) for c in map(int, a.conditions.split(","))]
    kinds = np.array([r.kind for r in s.test_recipes])

    def agg(arrays):
        arrays = [x for x in arrays if x is not None]
        if not arrays:
            return None
        seeds = [float(np.nanmean(x)) for x in arrays]
        per = np.nanmean(np.stack(arrays), 0)
        return dict(mean=float(np.mean(seeds)), sd=float(np.std(seeds)), ci=bootstrap_ci(per)[1], per=per)

    def get(results: dict, key: str, c: int):
        return results[key][c]["spearman"] if key in results and c in results[key] else None

    def fmt(x) -> str:
        return "-" if x is None else f"{x['mean']:.3f}+-{x['sd']:.3f} [{x['ci'][0]:.3f},{x['ci'][1]:.3f}]"

    table = {}
    for which in ("agents", "scripted"):
        log.info("---- %s: Spearman, mean over seeds +- sd [95%% bootstrap over strategies]", which)
        rows = []
        for kind in READERS + ("playread-control",):
            seeds = SEEDS["playread" if kind == "playread-control" else kind]
            expanded = {kc: agg([get(load(f"{a.dir}/eval_{which}_{kind}_ts{t}.pt"), f"{kind}_ts{t}@k{kc[0]}", kc[1])
                                 for t in seeds]) for kc in cells}  # fmt: skip
            rows.append((kind, "expanded", expanded))
            if which == "agents" and kind in READERS:
                rows.append((kind, "original", {kc: agg([get(original, f"{kind}_ts{t}@k{kc[0]}", kc[1]) for t in seeds])
                                                for kc in cells}))  # fmt: skip
        for method in ("embed", "blade_chest"):
            key = (lambda k: f"embed@k{k}") if method == "embed" else (lambda k: "blade_chest")
            rows.append((method, "expanded", {kc: agg([get(outcome[which], key(kc[0]), kc[1])]) for kc in cells}))
            if which == "agents":
                rows.append((method, "original", {kc: agg([get(original, key(kc[0]), kc[1])]) for kc in cells}))
        if which == "agents":
            rows.append(("bc", "unchanged", {kc: agg([get(original, f"bc@k{kc[0]}", kc[1])]) for kc in cells}))
            rows.append(("ceiling", "", {kc: agg([get(original, "ceiling", kc[1])]) for kc in cells}))
        for method, population, row in rows:
            if any(v is not None for v in row.values()):
                line = "  ".join(f"k{k}/c{c} {fmt(row[(k, c)])}" for k, c in cells)
                log.info("%28s %10s %s", method, population, line)
                table[(which, method, population)] = row
    log.info("---- expanded - original, test agents (paired over agents, 95%% bootstrap)")
    g = np.random.default_rng(0)
    for (which, method, population), row in table.items():
        before = table.get((which, method, "original"))
        if population != "expanded" or before is None:
            continue
        parts = []
        for kc in cells:
            if row[kc] is None or before[kc] is None:
                continue
            d = row[kc]["per"] - before[kc]["per"]
            d = d[np.isfinite(d)]
            boot = [g.choice(d, len(d)).mean() for _ in range(4000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            parts.append(f"k{kc[0]}/c{kc[1]} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")
        log.info("%28s: %s", method, "  ".join(parts))
    log.info("---- per recipe, test agents, original -> expanded")
    for (which, method, population), row in table.items():
        before = table.get((which, method, "original"))
        if population != "expanded" or before is None:
            continue
        for recipe in dict.fromkeys(kinds):
            sel = kinds == recipe
            log.info("%28s %14s: %s", method, recipe, "  ".join(
                f"k{k}/c{c} {np.nanmean(before[(k, c)]['per'][sel]):.3f}->{np.nanmean(row[(k, c)]['per'][sel]):.3f}"
                for k, c in cells if row[(k, c)] is not None and before[(k, c)] is not None))  # fmt: skip
    torch.save(dict(choice=choice, table=table), f"{a.dir}/report.pt")
    log.info("report done")


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    os.makedirs(a.dir, exist_ok=True)
    if a.stage == "select":
        select_stage(a, log)
        return
    s = Setup(a, log)
    if a.stage in ("finetune", "control"):
        train_stage(a, s, log, control=a.stage == "control")
    elif a.stage == "evaluate":
        evaluate_stage(a, s, log)
    elif a.stage == "outcome":
        outcome_stage(a, s, log)
    else:
        report_stage(a, s, log)


if __name__ == "__main__":
    main()
