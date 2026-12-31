"""Ground truth files and a resumable store of scored predictions."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from playread.evaluation.metrics import bootstrap_ci, by_group, mae, sign_accuracy, spearman
from playread.games.hill import HELDOUT_CONDITIONS, STANDARD_CONDITION

logger = logging.getLogger(__name__)


def load_truth(path: str, test: Sequence[int], pool: Sequence[int]) -> dict[int, Tensor]:
    """Ground truth {condition: [n_test, n_pool]} from a file written by `experiments/hill/truth.py`.

    A companion file `<path without .pt>_sits.pt` with other conditions is merged in when it exists.
    Both files must list exactly the given test strategies and pool opponents.
    """
    files = [path]
    companion = path[:-3] + "_sits.pt"
    if path.endswith(".pt") and os.path.exists(companion):
        files.append(companion)
    truth, n_starts = {}, None
    for f in files:
        obj = torch.load(f, weights_only=False)
        if "test" in obj and list(obj["test"]) != list(test):
            raise ValueError(f"{f}: test strategies differ")
        if "pool" in obj and list(obj["pool"]) != list(pool):
            raise ValueError(f"{f}: pool opponents differ")
        if set(obj["truth"]) & set(truth):
            raise ValueError(f"{f} repeats conditions")
        if n_starts is not None and obj.get("M") != n_starts:
            raise ValueError(f"{f} averages over a different number of starts")
        n_starts = obj.get("M")
        truth.update(obj["truth"])
    for t in truth.values():
        if t.shape != (len(test), len(pool)):
            raise ValueError(f"truth of shape {tuple(t.shape)} for {len(test)} strategies and {len(pool)} opponents")
    return truth


def condition_label(condition: int) -> str:
    if condition in HELDOUT_CONDITIONS:
        return "held-out"
    return "standard" if condition == STANDARD_CONDITION else "trained"


class ResultStore:
    """Scored predictions {name: {condition: entry}}, saved after every entry.

    An existing file is loaded, so an interrupted run resumes where it stopped.
    """

    def __init__(
        self, path: str, truth: dict[int, Tensor], groups: np.ndarray, log: Callable[[str], None] = logger.info
    ):
        self.path, self.truth, self.groups, self.log = path, truth, groups, log
        self.results = torch.load(path, weights_only=False) if os.path.exists(path) else {"families": groups}

    def has(self, name: str, condition: int) -> bool:
        return condition in self.results.get(name, {})

    def add(self, name: str, condition: int, pred: Tensor, **extra) -> dict:
        pred = pred.detach().cpu()
        true = self.truth[condition].numpy()
        rho, err, acc = spearman(pred.numpy(), true), mae(pred.numpy(), true), sign_accuracy(pred.numpy(), true)
        mean, (lo, hi) = bootstrap_ci(rho)
        groups = "  ".join(f"{g} {v[0]:.2f}" for g, v in by_group(rho, self.groups).items())
        self.log(
            f"{name:>22} @c{condition} [{condition_label(condition):>8}]: Spearman {mean:.3f} [{lo:.3f},{hi:.3f}]  "
            f"MAE {np.nanmean(err):.3f}  sign {np.nanmean(acc):.3f} | {groups}"
        )
        entry = dict(pred=pred, spearman=rho, mae=err, acc=acc, **extra)
        self.results.setdefault(name, {})[condition] = entry
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        torch.save(self.results, self.path)
        return entry
