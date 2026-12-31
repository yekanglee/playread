"""Which condition a strategy is weakest under, judged from the play of its inferred policy.

For every held-out strategy the mean margin against the evaluation pool under each condition forms a
profile. A method is scored on how well its predicted profile orders the conditions (Spearman), whether it
names the true weakest condition (top-1), and the margin lost by trusting it (regret). Wind -w and +w are
the same game rotated by 180 degrees, so which of two mirror conditions is weaker in the truth is decided
by its noise; the mirror scores count the twin as correct.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def mirror_twins(conditions: Sequence[tuple[float, float]]) -> dict[int, int]:
    """Condition index -> index of its wind mirror (itself without wind)."""
    conditions = list(conditions)
    return {c: conditions.index((conditions[c][0], -conditions[c][1])) for c in range(len(conditions))}


def rank_correlation(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Row-wise Spearman (Pearson correlation of ranks) of continuous values without ties, for as few
    as three columns."""
    rp = np.argsort(np.argsort(p, 1), 1).astype(float)
    rt = np.argsort(np.argsort(t, 1), 1).astype(float)
    rp -= rp.mean(1, keepdims=True)
    rt -= rt.mean(1, keepdims=True)
    return (rp * rt).sum(1) / np.sqrt((rp**2).sum(1) * (rt**2).sum(1))


def _mirror_hit(sub: Sequence[int], twin: dict[int, int], chosen: np.ndarray, best: np.ndarray) -> np.ndarray:
    return np.array([sub[p] in (sub[q], twin[sub[q]]) for p, q in zip(chosen, best)], float)


def _mirror_chance(sub: Sequence[int], twin: dict[int, int], best: np.ndarray) -> np.ndarray:
    return np.array([len({sub[q], twin[sub[q]]} & set(sub)) / len(sub) for q in best])


def condition_metrics(pred: np.ndarray, true: np.ndarray, sub: Sequence[int], twin: dict[int, int]) -> dict:
    """Per-strategy scores of predicted mean margins pred [n, len(sub)] against the true ones on the
    conditions `sub`, for the weakest condition and (prefix s_) the strongest."""
    t = true
    rows = np.arange(len(t))
    t_min, t_arg, p_arg = t.min(1), t.argmin(1), pred.argmin(1)
    t_argmax, p_argmax = t.argmax(1), pred.argmax(1)
    return dict(
        rho=rank_correlation(pred, t),
        top1=(p_arg == t_arg).astype(float),
        top1_mirror=_mirror_hit(sub, twin, p_arg, t_arg),
        chance_mirror=_mirror_chance(sub, twin, t_arg),
        regret=t[rows, p_arg] - t_min,
        s_top1=(p_argmax == t_argmax).astype(float),
        s_top1_mirror=_mirror_hit(sub, twin, p_argmax, t_argmax),
        s_regret=t.max(1) - t[rows, p_argmax],
    )


def pair_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """The weakest (opponent, condition) pair of every strategy from margins [n, C, P]: top-1, regret, and
    the number of pairs truly weaker than the chosen one."""
    n = pred.shape[0]
    pf, tf = pred.reshape(n, -1), true.reshape(n, -1)
    pi, ti = pf.argmin(1), tf.argmin(1)
    rank = np.array([(tf[i] < tf[i, pi[i]]).sum() for i in range(n)], float)
    return dict(pair_top1=(pi == ti).astype(float), pair_regret=tf[np.arange(n), pi] - tf.min(1), pair_rank=rank)


def bootstrap_interval(x: np.ndarray, rng: np.random.Generator, n_resamples: int = 10000) -> np.ndarray:
    """95% bootstrap interval of the mean of x, NaNs dropped."""
    x = x[~np.isnan(x)]
    idx = rng.integers(len(x), size=(n_resamples, len(x)))
    return np.quantile(x[idx].mean(1), [0.025, 0.975])


def profile_scores(pred: np.ndarray, true: np.ndarray, heldout: Sequence[int], twin: dict[int, int]) -> dict:
    """Per-strategy scores of predicted margins pred [n, C, P] against true margins [n, C, P], on all
    conditions (prefix all_), on the held-out ones (ho_) and over (opponent, condition) pairs."""
    pm, tm = pred.mean(2), true.mean(2)
    every = list(range(pred.shape[1]))
    scores = {f"all_{k}": v for k, v in condition_metrics(pm, tm, every, twin).items()}
    scores.update({f"ho_{k}": v for k, v in condition_metrics(pm[:, heldout], tm[:, heldout], heldout, twin).items()})
    scores.update(pair_metrics(pred, true))
    return scores


def summarize(
    label: str, k: int, preds: Sequence[np.ndarray], true: np.ndarray, heldout: Sequence[int], twin: dict[int, int]
) -> dict:
    """Scores of one method from its predictions [n, C, P], one array per training seed.

    Per-strategy values are averaged over seeds (kept under "_ps"); every score gets its mean, a 95%
    bootstrap interval over strategies, the sd over seeds of the per-seed means and those means.
    """
    rng = np.random.default_rng(0)
    out = dict(label=label, k=k, n_seeds=len(preds), _ps={})
    per_seed = [profile_scores(p, true, heldout, twin) for p in preds]
    for key in per_seed[0]:
        arr = np.stack([d[key] for d in per_seed])  # [seeds, n]
        seed_means = np.nanmean(arr, 1)
        out["_ps"][key] = arr.mean(0)
        out[key] = dict(
            mean=float(np.nanmean(arr.mean(0))),
            ci=[float(c) for c in bootstrap_interval(arr.mean(0), rng)],
            seed_sd=float(np.std(seed_means, ddof=1)) if len(per_seed) > 1 else float("nan"),
            per_seed=[float(v) for v in seed_means],
        )
    return out


def constant_references(true: np.ndarray, sub: Sequence[int], twin: dict[int, int]) -> dict:
    """References for predictions that cannot vary with the condition, from true mean margins [n, C].

    A constant profile names a uniformly random condition: chance top-1 and the expected regret. The best
    constant condition is the one most often weakest in the truth (chosen with the truth, so optimistic).
    """
    t = true[:, sub]
    t_min, t_arg = t.min(1), t.argmin(1)
    uniform_regret = t.mean(1) - t_min
    counts = np.bincount(t_arg, minlength=len(sub))
    best = int(counts.argmax())
    t_argmax = t.argmax(1)
    s_counts = np.bincount(t_argmax, minlength=len(sub))
    s_best = int(s_counts.argmax())
    s_regret = t.max(1) - t.mean(1)
    strong = dict(
        counts={sub[i]: int(c) for i, c in enumerate(s_counts)},
        uniform_regret=float(s_regret.mean()),
        uniform_regret_ci=[float(c) for c in bootstrap_interval(s_regret, np.random.default_rng(0))],
        mirror_chance=float(np.mean(_mirror_chance(sub, twin, t_argmax))),
        best_const=sub[s_best],
        best_const_top1=float((t_argmax == s_best).mean()),
        best_const_mirror=float(np.mean([sub[s_best] in (sub[q], twin[sub[q]]) for q in t_argmax])),
        best_const_regret=float((t.max(1) - t[:, s_best]).mean()),
    )
    return dict(
        strong=strong,
        counts={sub[i]: int(c) for i, c in enumerate(counts)},
        uniform_top1=1 / len(sub),
        uniform_regret=float(uniform_regret.mean()),
        uniform_regret_ci=[float(c) for c in bootstrap_interval(uniform_regret, np.random.default_rng(0))],
        best_const=sub[best],
        best_const_top1=float((t_arg == best).mean()),
        best_const_mirror=float(np.mean([sub[best] in (sub[q], twin[sub[q]]) for q in t_arg])),
        best_const_regret=float((t[:, best] - t_min).mean()),
        mirror_chance=float(np.mean(_mirror_chance(sub, twin, t_arg))),
    )
