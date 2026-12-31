"""The outcome embedding with a pairwise readout, given the physics as an input (appendix on changes of
dynamics and rules, upper block of the changed-physics table).

The label budget is the one of the published baseline, 5 million labeled matches (2.5 million cells of
the population's margin matrix, 2 starts each):

  * half of the cells keep their labels from the original physics, with a rule input of zero;
  * the other half are labeled again under rules drawn log-uniformly from games.hill.RULE_RANGES,
    --n_rules rules, each labeling its own random share of the cells, and the readout sees the rule as
    the seven log-ratios to the original values (HillRules.log_ratios).

Encoder, records, budgets, test strategies and readout steps are those of the published baseline
(train_baselines.py --method embedding). --no_rule_input keeps the same labels and feeds zeros. Every
test rule lies outside RULE_RANGES. Records are of the original physics; the rule enters only through
the readout. The truth under each rule comes from rule_change.py.

    python experiments/hill/rule_outcome_predictor.py --train_seed 0
    python experiments/hill/rule_outcome_predictor.py --train_seed 0 --no_rule_input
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
from torch import Tensor, nn

from playread.baselines.embedding import encode_all, train_encoder
from playread.data.hill import HillData, build_hill_data, population_margins, sample_record
from playread.evaluation.metrics import spearman
from playread.games.hill import CHANGED_RULES, RULE_FEATURES, STANDARD_CONDITION, HillRules, make_env, sample_rules
from playread.strategies.hill import ScriptedPolicy
from playread.utils import setup


class RulePairReadout(nn.Module):
    """The pairwise readout with the rule vector as an extra input, antisymmetric in the pair."""

    def __init__(self, d: int, hidden: int = 128, rule_dim: int = len(RULE_FEATURES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d + rule_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, ei: Tensor, ej: Tensor, rule: Tensor) -> Tensor:
        a = self.net(torch.cat([ei, ej, rule], -1))
        b = self.net(torch.cat([ej, ei, rule], -1))
        return (a - b)[..., 0] * 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--no_rule_input", action="store_true", help="the same labels, with the rule input at zero")
    p.add_argument("--seed", type=int, default=0, help="population and records")
    p.add_argument("--n_extra", type=int, default=4500)
    p.add_argument("--budgets", default="18,1")
    p.add_argument("--rules", default="standard,speed,force,step")
    p.add_argument("--n_rules", type=int, default=500)
    p.add_argument("--label_starts", type=int, default=2)
    p.add_argument("--encoder_epochs", type=int, default=60)
    p.add_argument("--readout_steps", type=int, default=5000)
    p.add_argument("--subset_seed", type=int, default=7)
    p.add_argument("--labels", default="", help="population labels; default the file train_baselines.py writes")
    p.add_argument("--rule_labels", default="", help="cache of the labels under random rules")
    p.add_argument("--truth", default="results/hill/rule_truth_{rule}_M32.pt", help="{rule} is filled in")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def rule_vector(rules: HillRules) -> Tensor:
    return torch.tensor(rules.log_ratios(), dtype=torch.float32)


def population_labels(path: str, data: HillData, starts: int, seed: int, device: str, log) -> tuple[Tensor, Tensor]:
    """The margin matrix of the training rows against the training strategies and its off-diagonal mask,
    as train_baselines.py builds them. Computed under a forked random stream when missing."""
    if os.path.exists(path):
        margins = torch.load(path)
        log.info("loaded labels %s", path)
    else:
        dev = torch.device(device)
        with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
            margins, _ = population_margins(data, starts, seed=seed + 5, device=device)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(margins, path)
    mask = torch.ones_like(margins)
    diagonal = torch.arange(len(data.train))
    mask[diagonal, diagonal] = 0.0
    return margins, mask


def rule_labels(data: HillData, rows: Tensor, cols: Tensor, n_rules: int, starts: int, device: str, log) -> dict:
    """Split the labeled cells (rows[c], cols[c]) in half and label the second half under random rules.

    Returns the cells kept on the original physics, the relabeled cells, the rule of each relabeled cell,
    the rules and the new labels.
    """
    g = torch.Generator().manual_seed(6900)
    perm = torch.randperm(len(rows), generator=g)
    n_half = len(perm) // 2
    std_cells, rule_cells = perm[: len(perm) - n_half], perm[len(perm) - n_half :]
    rules = [sample_rules(g) for _ in range(n_rules)]
    owner = torch.randint(n_rules, (len(rule_cells),), generator=g)
    y = torch.zeros(len(rule_cells))
    ids = [data.ids[r] for r in data.train_rows]
    t0 = time.time()
    for q, rule in enumerate(rules):
        sel = rule_cells[owner == q]
        if len(sel) == 0:
            continue
        env = make_env(STANDARD_CONDITION, rule, device=device)
        generator = torch.Generator(device=device).manual_seed(69000 + q)
        a_ids = [ids[int(i)] for i in rows[sel]]
        b_ids = [data.train[int(j)] for j in cols[sel]]
        B = len(sel)
        policy_a = ScriptedPolicy([data.population[i]["params"] for i in a_ids] * starts, device)
        policy_b = ScriptedPolicy([data.population[j]["params"] for j in b_ids] * starts, device)
        with torch.no_grad():
            margin = env.match(policy_a, policy_b, B * starts, hard=True, generator=generator)
        y[owner == q] = margin.view(starts, B).mean(0).cpu()
        if q % 50 == 0:
            log.info("  rule %d/%d: %d cells (%.0fs)", q, n_rules, B, time.time() - t0)
    return dict(std_cells=std_cells, rule_cells=rule_cells, owner=owner, rules=[asdict(r) for r in rules], y=y)


def train_rule_readout(
    E: Tensor, rows: Tensor, cols: Tensor, y: Tensor, rule: Tensor, steps: int, seed: int, device: str, log
) -> RulePairReadout:
    """Fit the readout to labels y of cells (rows, cols) with rule inputs, batches of up to 65,536 cells."""
    torch.manual_seed(seed)
    readout = RulePairReadout(E.shape[1]).to(device)
    opt = torch.optim.Adam(readout.parameters(), lr=1e-3)
    generator = torch.Generator(device=device).manual_seed(seed)
    for step in range(steps):
        b = torch.randint(len(rows), (min(65536, len(rows)),), device=device, generator=generator)
        loss = ((readout(E[rows[b]], E[cols[b]], rule[b]) - y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            log.info("readout step %d: mse %.4f", step, float(loss))
    readout.requires_grad_(False)
    return readout


def main() -> None:
    a = parse_args()
    log = setup(threads=a.threads)
    dev = a.device
    data = build_hill_data(seed=a.seed, n_extra=a.n_extra, device=dev)
    margins, mask = population_labels(
        a.labels or f"results/hill/labels_x{a.n_extra}_seed{a.seed}_M{a.label_starts}.pt",
        data, a.label_starts, a.seed, dev, log,
    )  # fmt: skip
    rows_all, cols_all = mask.nonzero(as_tuple=True)
    path = a.rule_labels or f"results/hill/rule_labels_x{a.n_extra}_M{a.label_starts}_R{a.n_rules}.pt"
    if os.path.exists(path):
        L = torch.load(path, weights_only=False)
        log.info("loaded %s", path)
    else:
        L = rule_labels(data, rows_all, cols_all, a.n_rules, a.label_starts, dev, log)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(L, path)

    gain = 0.0 if a.no_rule_input else 1.0
    V = torch.stack([rule_vector(HillRules(**r)) for r in L["rules"]])
    std, rel = L["std_cells"], L["rule_cells"]
    rows = torch.cat([rows_all[std], rows_all[rel]]).to(dev)
    cols = torch.cat([cols_all[std], cols_all[rel]]).to(dev)
    y = torch.cat([margins[rows_all[std], cols_all[std]], L["y"]]).to(dev)
    rule = torch.cat([torch.zeros(len(std), len(RULE_FEATURES)), V[L["owner"]]]).to(dev) * gain
    log.info("%d cells (%d original physics, %d random rules), rule input %s",
             len(rows), len(std), len(rel), "off" if a.no_rule_input else "on")  # fmt: skip

    enc = train_encoder(data.records, data.train_rows, epochs=a.encoder_epochs, seed=a.train_seed, device=dev,
                        log=log.info)  # fmt: skip
    E_train = encode_all(enc, {key: data.records[key][data.train_rows] for key in ("state", "action", "opp_action")},
                         dev)  # fmt: skip
    readout = train_rule_readout(E_train, rows, cols, y, rule, a.readout_steps, a.train_seed, dev, log)

    tag = f"{'no_rule' if a.no_rule_input else 'rule'}_ts{a.train_seed}"
    out_path = a.out or f"results/hill/rule_outcome_predictor_{tag}.json"
    out = {}
    n_pool, n_test = len(data.pool), len(data.test_rows)
    for k in [int(x) for x in a.budgets.split(",")]:
        E_test = encode_all(enc, sample_record(data.records, data.test_rows, k, a.subset_seed + k), dev)
        for name in a.rules.split(","):
            truth = torch.load(a.truth.format(rule=name), weights_only=False)["truth"]
            cond = (rule_vector(CHANGED_RULES[name]).to(dev) * gain)[None].expand(n_pool, -1)
            with torch.no_grad():
                pred = torch.stack([readout(E_test[t][None].expand(n_pool, -1), E_train[:n_pool], cond)
                                    for t in range(n_test)]).cpu()  # fmt: skip
            rho = spearman(pred.numpy(), truth.numpy())
            out[f"{tag}_{name}_k{k}"] = dict(spearman=float(np.nanmean(rho)), mae=float((pred - truth).abs().mean()))
            log.info("%s %-8s k=%2d: Spearman %.4f", tag, name, k, out[f"{tag}_{name}_k{k}"]["spearman"])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    log.info("saved %s", out_path)


if __name__ == "__main__":
    main()
