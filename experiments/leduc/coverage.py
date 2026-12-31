"""Covering the algorithm families in the population: leave one family out (Table 16).

For each held-out family F among cfr, cfr+, es-mccfr, os-mccfr and xfp, the expanded population is the
training population plus the solver strategies of every other family (experiments/leduc/solver_strategies.py,
which also drops strategies identical to a held-out one). No strategy of F and no best response to a pool
opponent enters training. The reader is retrained from scratch with the configuration of
experiments/leduc/train_reader.py (two seeds), the basis and the shrinkage prior are refit, and lam and alpha
are retuned on the validation strategies of the population. Each fold reads the held-out strategies of F
and the best responses from the records of experiments/leduc/read_solver_strategies.py, whose output
supplies the original-population columns.

--weight sets the probability that a training row is drawn from the added strategies: "u" (uniform over the
rows, their natural share of about 0.2), 0.5 or 0.8; the basis and the shrinkage prior get the same
weighting. The weight of a fold is chosen by nested validation that never reads F: a validation reader is
trained without the pair of families in VALIDATION and scored on the partner family G.

    python experiments/leduc/coverage.py --stage train --fold cfr --reader_seed 0      (GPU, per fold and seed)
    python experiments/leduc/coverage.py --stage basis --fold cfr                      (per fold)
    python experiments/leduc/coverage.py --stage eval --fold cfr                       (per fold)
    python experiments/leduc/coverage.py --stage report
  weighted:
    python experiments/leduc/coverage.py --stage validate --split es-os --weight 0.5   (per split and weight)
    python experiments/leduc/coverage.py --stage choose
    then train, basis and eval with --weight W for the chosen W, and report --weighted
"""

from __future__ import annotations

import argparse
import hashlib
import os

import numpy as np
import torch
from scipy.stats import rankdata

from playread.baselines.leduc import PopulationBaselines, fit_basis
from playread.data.leduc import BUDGETS, N_PROBE_TOKEN, REGIMES, build_split, rank_correlation
from playread.evaluation.metrics import spearman
from playread.games.leduc import LeducTree, SequenceFormBR, check_valid, normalise
from playread.models.leduc import LeducPlayRead
from playread.strategies.leduc import solver_additions, solver_key
from playread.training.leduc import train_reader
from playread.utils import setup

FOLDS = ("cfr", "cfr+", "es-mccfr", "os-mccfr", "xfp")
SLUG = {"cfr": "cfr", "cfr+": "cfrplus", "es-mccfr": "es", "os-mccfr": "os", "xfp": "xfp"}
WEIGHTS = ("u", "0.5", "0.8")
SPLITS = {"cfr-cfrplus": ("cfr", "cfr+"), "es-os": ("es-mccfr", "os-mccfr"), "xfp-cfr": ("xfp", "cfr")}
VALIDATION = {"cfr": ("cfr-cfrplus", "cfr+"), "cfr+": ("cfr-cfrplus", "cfr"), "es-mccfr": ("es-os", "os-mccfr"),
              "os-mccfr": ("es-os", "es-mccfr"), "xfp": ("xfp-cfr", "cfr")}  # fmt: skip
ALGORITHM_SET = 2
READ_KS = (16, 64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["train", "basis", "eval", "report", "validate", "choose"])
    p.add_argument("--fold", choices=FOLDS)
    p.add_argument("--split", choices=list(SPLITS))
    p.add_argument("--weight", default="u", choices=WEIGHTS)
    p.add_argument("--weighted", action="store_true", help="report: add the folds at their validated weight")
    p.add_argument("--reader_seed", type=int, default=0)
    p.add_argument("--reader_seeds", default="0,1")
    p.add_argument("--seed", type=int, default=0, help="population seed")
    p.add_argument("--strategies", default="results/leduc/solver_strategies.pt")
    p.add_argument("--original", default="results/leduc/solver_reads.pt", help="read_solver_strategies.py output")
    p.add_argument("--dir", default="results/leduc/coverage")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n_query", type=int, default=96)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--dagger_from", type=float, default=0.6)
    p.add_argument("--dagger_every", type=int, default=2)
    p.add_argument("--n_tgt_hands", type=int, default=16)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--basis_epochs", type=int, default=3000)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class Coverage:
    """The population, the solver strategies, the held-out set with its truth and records, and file names."""

    def __init__(self, a: argparse.Namespace, log):
        self.a, self.log = a, log
        self.tree = LeducTree()
        self.split = build_split(self.tree, seed=a.seed, log=log)
        self.kmax = max(BUDGETS)
        S = torch.load(a.strategies, map_location="cpu", weights_only=False)
        self.tabs, self.meta, self.heldout, self.folds = S["tabs"], S["meta"], S["heldout"], S["folds"]
        self.alg = self.tabs[self.heldout]
        self.keys = [solver_key(self.meta[i]) for i in self.heldout]
        self.fast = SequenceFormBR(self.tree)
        self.truth = self.tree.margins(self.alg, self.split.pool)
        self.expl = self.fast.exploitability(self.alg)
        self.records = self.split.test_records(self.alg, self.kmax, ALGORITHM_SET)
        os.makedirs(a.dir, exist_ok=True)

    def rows_of(self, family: str) -> list[int]:
        return [i for i, key in enumerate(self.keys) if key[0] == family]

    def population(self, exclude, weight: str):
        """Expanded tables, fit rows, additions, row weights omega and the batch-row distribution."""
        add = solver_additions(self.tabs, self.meta, self.heldout, exclude)
        tables = np.concatenate([self.split.tables, self.tabs[add]])
        fit = self.split.fit_rows + list(range(len(self.split.tables), len(tables)))
        n0, n1 = len(self.split.fit_rows), len(add)
        if weight == "u":
            return tables, fit, add, np.full(len(fit), 1.0 / len(fit)), None
        w = float(weight)
        omega = np.concatenate([np.full(n0, (1 - w) / n0), np.full(n1, w / n1)])
        return tables, fit, add, omega, omega

    def fold_population(self, fold: str, weight: str):
        out = self.population([fold], weight)
        assert hashlib.md5(self.tabs[out[2]].tobytes()).hexdigest()[:12] == self.folds[fold]["hash"]
        return out

    def path(self, kind: str, name: str, weight: str = "u", seed: int | None = None) -> str:
        return os.path.join(self.a.dir, f"{name}_w{weight}" + ("" if seed is None else f"_s{seed}") + f"_{kind}.pt")

    def new_reader(self) -> LeducPlayRead:
        a = self.a
        return LeducPlayRead(self.tree, d=a.d, heads=a.heads, enc_layers=a.enc_layers, dec_layers=a.dec_layers,
                             n_probe=N_PROBE_TOKEN)  # fmt: skip

    def load_reader(self, path: str) -> LeducPlayRead:
        model = self.new_reader()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state"])
        return model.eval().requires_grad_(False)

    def train(self, tables, fit, row_p, seed: int) -> dict:
        a, split = self.a, self.split
        records = split.train_records(tables, self.kmax)
        targets = split.targets(tables, a.n_tgt_hands)
        torch.manual_seed(seed)
        model = self.new_reader().to(a.device)
        hist = train_reader(
            model, self.tree, [records[m] for m in REGIMES], fit, targets, tables, BUDGETS, steps=a.steps,
            batch=a.batch, n_query=a.n_query, lr=a.lr, dagger_from=a.dagger_from, dagger_every=a.dagger_every,
            pool=split.pool, row_p=row_p, seed=seed, device=a.device, log=self.log, log_every=max(1, a.steps // 15),
        )  # fmt: skip
        return dict(state={k: v.cpu() for k, v in model.state_dict().items()}, hist=hist, seed=seed)

    def score(self, tables: np.ndarray, rows: list[int]) -> dict:
        assert check_valid(self.tree, tables)["ok"]
        pred = self.tree.margins(tables, self.split.pool)
        truth = self.truth[rows]
        return dict(spearman=spearman(pred, truth), mae=np.abs(pred - truth).mean(1),
                    expl_read=self.fast.exploitability(tables), pred=pred)  # fmt: skip


def stage_train(c: Coverage) -> None:
    a = c.a
    tables, fit, add, _, row_p = c.fold_population(a.fold, a.weight)
    c.log(f"fold {a.fold}, weight {a.weight}: {len(add)} added strategies, {len(fit)} fit rows")
    out = c.train(tables, fit, row_p, a.reader_seed) | dict(fold=a.fold, weight=a.weight, n_add=len(add))
    torch.save(out, c.path("reader", SLUG[a.fold], a.weight, a.reader_seed))


def stage_basis(c: Coverage) -> None:
    a = c.a
    tables, fit, _, omega, row_p = c.fold_population(a.fold, a.weight)
    if row_p is None:
        popmean = tables[fit].mean(0)
        basis, mu, prec = fit_basis(c.tree, tables, fit, K=a.K, epochs=a.basis_epochs, seed=a.seed, log=c.log)
    else:
        popmean = (omega[:, None, None] * tables[fit]).sum(0)
        basis, mu, prec = fit_basis(c.tree, tables, fit, K=a.K, epochs=a.basis_epochs, seed=a.seed, weights=omega,
                                    log=c.log)  # fmt: skip
    baselines = PopulationBaselines(c.tree, basis, mu, prec, popmean)
    tune = baselines.tune(c.split.train_records(tables, c.kmax), c.split.val_rows, c.kmax)
    c.log(f"fold {a.fold}, weight {a.weight}: lam {baselines.lam}, alpha {baselines.alpha}")
    torch.save(baselines.state_dict() | dict(tune=tune), c.path("basis", SLUG[a.fold], a.weight))


def stage_eval(c: Coverage) -> None:
    a = c.a
    baselines = PopulationBaselines.from_state_dict(c.tree, torch.load(c.path("basis", SLUG[a.fold], a.weight),
                                                                       weights_only=False), K=a.K)  # fmt: skip
    readers = {}
    for s in (int(x) for x in a.reader_seeds.split(",")):
        path = c.path("reader", SLUG[a.fold], a.weight, s)
        if os.path.exists(path):
            readers[f"ours{s}"] = c.load_reader(path)
    scores = {}
    for name, rows in (("heldout", c.rows_of(a.fold)), ("br", c.rows_of("br-pool"))):
        for m in REGIMES:
            for k in BUDGETS:
                for method in ("shrinkage", "basis"):
                    scores[(name, m, k, method)] = c.score(baselines.read(method, c.records[m], rows, k, m), rows)
                for r, model in readers.items():
                    scores[(name, m, k, r)] = c.score(model.infer_tables(c.records[m], rows, k, chunk=8), rows)
            c.log(f"  {name}/{m} scored ({len(rows)} strategies, readers {list(readers)})")
    torch.save(dict(scores=scores, readers=list(readers), lam=baselines.lam, alpha=baselines.alpha),
               c.path("eval", SLUG[a.fold], a.weight))  # fmt: skip


def stage_validate(c: Coverage) -> None:
    a = c.a
    tables, fit, add, _, row_p = c.population(SPLITS[a.split], a.weight)
    c.log(f"split {a.split} (without {SPLITS[a.split]}): {len(add)} added strategies, weight {a.weight}")
    out = c.train(tables, fit, row_p, 0)
    model = c.new_reader()
    model.load_state_dict(out["state"])
    model.eval()
    val = {}
    for family in sorted({g for s, g in VALIDATION.values() if s == a.split}):
        rows = c.rows_of(family)
        for m in REGIMES:
            for k in BUDGETS:
                val[(family, m, k)] = c.score(model.infer_tables(c.records[m], rows, k, chunk=8), rows)["spearman"]
            c.log(f"  {family} {m}: " + ", ".join(f"k={k} {np.nanmean(val[(family, m, k)]):.3f}" for k in BUDGETS))
    torch.save(out | dict(val=val), c.path("validation", a.split, a.weight))


def stage_choose(c: Coverage) -> None:
    """Per fold, the weight with the largest mean payoff Spearman of the partner family over the budgets
    (probe records); an exact tie goes to the smaller weight."""
    choice = {}
    for fold, (split, partner) in VALIDATION.items():
        crit = {}
        for w in WEIGHTS:
            val = torch.load(c.path("validation", split, w), weights_only=False)["val"]
            crit[w] = float(np.mean([np.nanmean(val[(partner, "probe", k)]) for k in BUDGETS]))
        best = max(crit.values())
        choice[fold] = dict(weight=next(w for w in WEIGHTS if crit[w] == best), criterion=crit, partner=partner)
        c.log(f"  fold {fold}: validation on {partner} " + ", ".join(f"w {w} {v:.4f}" for w, v in crit.items())
              + f" -> {choice[fold]['weight']}")  # fmt: skip
    torch.save(choice, os.path.join(c.a.dir, "choice.pt"))


class Report:
    """Per-strategy scores of every method, pooled over the folds or per fold.

    Methods: tabular, shrinkage_o, basis_o, ours_o0, ours_o1 on the original population; shrinkage_x,
    basis_x, ours_x<seed> on the expanded one; shrinkage_w, basis_w, ours_w<seed> at the validated weight
    (the uniform runs where validation chose "u"). ours_o, ours_x and ours_w average the readers.
    """

    original = ("tabular", "shrinkage_o", "basis_o", "ours_o0", "ours_o1")

    def __init__(self, c: Coverage, weighted: bool):
        self.c = c
        O = torch.load(c.a.original, map_location="cpu", weights_only=False)
        readers = [m for m in O["methods"] if m.startswith("ours")][:2]
        names = dict(zip(self.original, ("tabular", "shrinkage", "basis", *readers)))
        self.orig = {(m, k, x): O["scores"][(m, k, y)] for x, y in names.items() for m in REGIMES for k in BUDGETS}
        self.famrows = {f: c.rows_of(f) for f in FOLDS}
        self.evals = {(f, "x"): torch.load(c.path("eval", SLUG[f]), weights_only=False) for f in FOLDS}
        common = set.intersection(*(set(v["readers"]) for v in self.evals.values()))
        self.seeds = sorted(int(r.removeprefix("ours")) for r in common)
        self.groups = ["pooled", *FOLDS]
        self.choice = {}
        if weighted:
            self.choice = {f: v["weight"] for f, v in torch.load(os.path.join(c.a.dir, "choice.pt")).items()}
            for f, w in self.choice.items():
                path = c.path("eval", SLUG[f], w)
                self.evals[(f, "w")] = self.evals[(f, "x")] if w == "u" else torch.load(path, weights_only=False)

    def parts(self, method: str) -> list[str]:
        if method in ("ours_x", "ours_w"):
            return [f"{method}{s}" for s in self.seeds]
        return ["ours_o0", "ours_o1"] if method == "ours_o" else [method]

    def fold_scores(self, fold: str, method: str, regime: str, k: int) -> dict:
        if method in self.original:
            return {f: v[self.famrows[fold]] for f, v in self.orig[(regime, k, method)].items()}
        family, variant = method.rsplit("_", 1)
        name = family if family != "ours" else f"ours{variant[1:]}"
        return self.evals[(fold, variant[0])]["scores"][("heldout", regime, k, name)]

    def get(self, field: str, group: str, regime: str, k: int, method: str) -> np.ndarray:
        parts = self.parts(method)
        if len(parts) > 1:
            return np.mean([self.get(field, group, regime, k, p) for p in parts], 0)
        if group == "pooled":
            return np.concatenate([self.get(field, f, regime, k, method) for f in FOLDS])
        return self.fold_scores(group, method, regime, k)[field]

    def truth_expl(self, group: str) -> np.ndarray:
        rows = sum((self.famrows[f] for f in FOLDS), []) if group == "pooled" else self.famrows[group]
        return self.c.expl[rows]

    def expl_rank(self, group: str, regime: str, k: int, method: str) -> float:
        parts = self.parts(method)
        if len(parts) > 1:
            return float(np.mean([self.expl_rank(group, regime, k, p) for p in parts]))
        return rank_correlation(self.get("expl_read", group, regime, k, method), self.truth_expl(group))


def spearman_ties(x, y) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def paired(R: Report, label, groups, regimes, a, b, rng, n_boot, log) -> dict:
    log(f"\n  {label}: paired over strategies, 95% bootstrap interval ({n_boot} resamples)")
    out = {}
    for g in groups:
        for m in regimes:
            for k in BUDGETS:
                d = R.get("spearman", g, m, k, a) - R.get("spearman", g, m, k, b)
                dm = R.get("mae", g, m, k, a) - R.get("mae", g, m, k, b)
                idx = rng.integers(0, len(d), (n_boot, len(d)))
                ci = np.percentile(np.nanmean(d[idx], 1), [2.5, 97.5])
                cim = np.percentile(dm[idx].mean(1), [2.5, 97.5])
                truth = R.truth_expl(g)
                ea = [R.get("expl_read", g, m, k, x) for x in R.parts(a)]
                eb = [R.get("expl_read", g, m, k, x) for x in R.parts(b)]
                de = R.expl_rank(g, m, k, a) - R.expl_rank(g, m, k, b)
                bv = [np.mean([spearman_ties(e[i], truth[i]) for e in ea])
                      - np.mean([spearman_ties(e[i], truth[i]) for e in eb]) for i in idx]  # fmt: skip
                cie = np.percentile(bv, [2.5, 97.5])
                out[(g, m, k)] = dict(sp=float(np.nanmean(d)), sp_ci=ci, better=float((d > 0).mean()),
                                      mae=float(dm.mean()), mae_ci=cim, ex=float(de), ex_ci=cie)  # fmt: skip
                log(f"{g:>10} {m:>6} {k:>3} | payoff Spearman {np.nanmean(d):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] "
                    f"{(d > 0).mean():>4.0%} | MAE {dm.mean():+.3f} [{cim[0]:+.3f}, {cim[1]:+.3f}] | "
                    f"exploitability Spearman {de:+.3f} [{cie[0]:+.3f}, {cie[1]:+.3f}]")  # fmt: skip
    return out


def individuation(pred: np.ndarray, truth: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Per strategy i: share of the other strategies j of its family with |pred_i - truth_i| < |pred_i - truth_j|
    (mean over the pool); a strategy in the low third is compared with the other low-third members only."""
    D = np.abs(pred[:, None, :] - truth[None, :, :]).mean(-1)
    out = np.zeros(len(truth))
    for i in range(len(truth)):
        others = [j for j in range(len(truth)) if j != i and (not low[i] or low[j])]
        out[i] = (D[i, i] < D[i, others]).mean() if others else np.nan
    return out


def stage_report(c: Coverage) -> None:
    a, log = c.a, c.log
    R = Report(c, a.weighted)
    cols = ["tabular", "shrinkage_o", "shrinkage_x", "basis_o", "basis_x", "ours_o", *R.parts("ours_x"), "ours_x"]
    n_pool = len(R.get("spearman", "pooled", "probe", 1, "basis_x"))
    log(f"\n{n_pool} held-out strategies pooled over the folds; -o original population, -x expanded; "
        f"ours_o averages two readers, ours_x the reader seeds {R.seeds}")  # fmt: skip
    for title, fn in (
        ("payoff Spearman", lambda g, m, k, x: float(np.nanmean(R.get("spearman", g, m, k, x)))),
        ("payoff MAE", lambda g, m, k, x: float(np.mean(R.get("mae", g, m, k, x)))),
        ("exploitability Spearman", R.expl_rank),
    ):  # fmt: skip
        log(f"\n  {title}\n{'group':>10} {'regime':>6} {'k':>3} | " + " ".join(f"{x:>11}" for x in cols))
        for g in R.groups:
            for m in REGIMES:
                for k in BUDGETS:
                    log(f"{g:>10} {m:>6} {k:>3} | " + " ".join(f"{fn(g, m, k, x):>11.3f}" for x in cols))

    rng = np.random.default_rng(0)
    pairs = {}
    for label, groups, x, y in (
        ("ours_x minus ours_o (what the expanded population does for the reader)", R.groups, "ours_x", "ours_o"),
        ("basis_x minus basis_o (what it does for the basis)", R.groups, "basis_x", "basis_o"),
        ("ours_x minus basis_x (reader against basis, both expanded; Table 16)", R.groups, "ours_x", "basis_x"),
        ("ours_o minus basis_o (the original population)", ["pooled"], "ours_o", "basis_o"),
    ):  # fmt: skip
        pairs[label] = paired(R, label, groups, REGIMES, x, y, rng, a.n_boot, log)

    # recognition of the family or a read of the strategy: record-free references and individuation
    pooled = sum((R.famrows[f] for f in FOLDS), [])
    edge = np.quantile(c.expl[pooled], 1 / 3)
    low_all = c.expl[pooled] <= edge
    found = {}
    pool, mask = c.split.pool, c.tree.mask

    def add(name, pred, truth, low):
        none = np.zeros(len(truth), bool)
        found.setdefault(name, []).append((spearman(pred, truth), individuation(pred, truth, none),
                                           individuation(pred, truth, low)))  # fmt: skip

    for f in FOLDS:
        rows = R.famrows[f]
        truth, low = c.truth[rows], c.expl[rows] <= edge
        added = c.tabs[c.fold_population(f, "u")[2]]
        tv = np.stack([0.5 * np.abs(added - c.alg[r][None]).sum(-1).mean(-1) for r in rows])
        refs = {
            "population mean": normalise(c.split.popmean, mask),
            "mean of the additions": normalise(added.mean(0), mask),
            "least-exploitable addition": added[int(c.fast.exploitability(added).argmin())],
        }
        for name, tab in refs.items():
            add(name, np.repeat(c.tree.margins(tab[None], pool), len(rows), 0), truth, low)
        add("nearest addition (oracle)", c.tree.margins(added[tv.argmin(1)], pool), truth, low)
        for m in REGIMES:
            for k in READ_KS:
                for method in ("basis_x", *R.parts("ours_x")):
                    add(f"{method} {m} k={k}", R.fold_scores(f, method, m, k)["pred"], truth, low)
    log(f"\n  least exploitable third (exploitability <= {edge:.3f}, {int(low_all.sum())} strategies): payoff "
        "Spearman and individuation (0.5 = none; in the low third against low-third members only)")  # fmt: skip
    for name, v in found.items():
        sp, ind, ind_low = (np.concatenate([p[i] for p in v]) for i in range(3))
        log(f"  {name:>28}: payoff Spearman {np.nanmean(sp):.3f}, low third {np.nanmean(sp[low_all]):.3f}; "
            f"individuation {ind.mean():.3f}, low third {np.nanmean(ind_low[low_all]):.3f}")  # fmt: skip

    if a.weighted:
        log("\n  at the validated weight per fold: " + ", ".join(f"{f} {w}" for f, w in R.choice.items()))
        rng = np.random.default_rng(0)
        for label, groups, regimes, x, y in (
            ("ours_w minus basis_w (both at the validated weight)", R.groups, REGIMES, "ours_w", "basis_w"),
            ("ours_w minus basis_x", ["pooled"], REGIMES, "ours_w", "basis_x"),
            ("ours_w minus ours_x (what the weighting does for the reader)", R.groups, REGIMES, "ours_w", "ours_x"),
            ("basis_w minus basis_x (what it does for the basis)", ["pooled"], REGIMES, "basis_w", "basis_x"),
        ):  # fmt: skip
            pairs[label] = paired(R, label, groups, regimes, x, y, rng, a.n_boot, log)
    torch.save(dict(args=vars(a), paired=pairs, seeds=R.seeds, choice=R.choice), os.path.join(a.dir, "report.pt"))


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads).info
    c = Coverage(a, log)
    dict(train=stage_train, basis=stage_basis, eval=stage_eval, report=stage_report, validate=stage_validate,
         choose=stage_choose)[a.stage](c)  # fmt: skip


if __name__ == "__main__":
    main()
