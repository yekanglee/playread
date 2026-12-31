"""Agreement between predicted and true payoff rows.

All metrics take arrays [n_strategies, n_opponents] and return one value per strategy, so that means
and confidence intervals are taken over strategies.
"""

from __future__ import annotations

import numpy as np


def _rank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    r = np.empty_like(x)
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(pred, true) -> np.ndarray:
    """Spearman correlation of each row; NaN for rows with fewer than four finite pairs or no spread."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    out = np.full(pred.shape[0], np.nan)
    for i in range(pred.shape[0]):
        p, t = pred[i], true[i]
        ok = np.isfinite(p) & np.isfinite(t)
        if ok.sum() >= 4 and p[ok].std() > 1e-12 and t[ok].std() > 1e-12:
            out[i] = np.corrcoef(_rank(p[ok]), _rank(t[ok]))[0, 1]
    return out


def mae(pred, true) -> np.ndarray:
    return np.nanmean(np.abs(np.asarray(pred, float) - np.asarray(true, float)), axis=1)


def sign_accuracy(pred, true, dead_zone: float = 0.02) -> np.ndarray:
    """Share of opponents whose win or loss is predicted correctly, ignoring near-even true margins."""
    p, t = np.asarray(pred, float), np.asarray(true, float)
    decided = np.abs(t) > dead_zone
    return np.array(
        [np.mean(np.sign(p[i][decided[i]]) == np.sign(t[i][decided[i]])) if decided[i].sum() > 0 else np.nan
         for i in range(p.shape[0])]
    )  # fmt: skip


def bootstrap_ci(x, n: int = 2000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Mean and 95% bootstrap interval over the finite entries of x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(x.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def by_group(values, groups) -> dict[str, tuple[float, tuple[float, float]]]:
    """`bootstrap_ci` of the values of each group."""
    values, groups = np.asarray(values), np.asarray(groups)
    return {g: bootstrap_ci(values[groups == g]) for g in sorted(set(groups))}
