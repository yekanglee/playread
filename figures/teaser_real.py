"""Figure 1: one held-out strategy of the hill game.

Its true margin against 100 pool opponents under all nine conditions, beside the maps predicted from one
recorded episode by PlayRead, by behavioral cloning of that episode, and by an embedding with a pairwise
readout trained on outcomes (whose rows repeat, since it takes no condition). Predictions are averaged
over training seeds.

    python figures/teaser_real.py --results results
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from common import F, load_pt, parse_args, save, style
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr
from sources import BC_RUNS, EMBEDDING_RUNS, PLAYREAD_RUNS, TRUTH, TRUTH_OTHER, at

from playread.games.hill import CONDITIONS, TRAIN_CONDITIONS
from playread.strategies.hill import PROBE_NAMES

NAME = "fig_teaser_real"
BUDGET = 1
SUBSET_SEED = 7  # train_playread.py --subset_seed; the record of budget k is drawn with seed 7 + k
EPISODES_PER_PROBE = 3


def mean_predictions(files: list[str], k: int = BUDGET) -> dict[int, np.ndarray]:
    """Mean over files of the [n_test, n_pool] predictions per condition, read from the key of budget k."""
    out: dict[int, list[np.ndarray]] = {}
    for f in files:
        d = load_pt(f)
        keys = [key for key in d if isinstance(key, str) and key.endswith(f"@k{k}")]
        if len(keys) != 1:
            raise ValueError(f"{f}: expected one key for budget {k}, found {keys}")
        for c, v in d[keys[0]].items():
            if isinstance(c, int):
                out.setdefault(c, []).append(np.asarray(v["pred"] if isinstance(v, dict) else v))
    return {c: np.mean(v, 0) for c, v in out.items()}


def recorded_condition(row: int, n_test: int, k: int = BUDGET) -> int:
    """Condition of the episode in the k-episode record of test row `row`.

    Repeats the draw of `playread.data.hill.sample_record` and the condition rule of `record_probes_cross`
    (episode e against probe p is played under TRAIN_CONDITIONS[(p + e) % 6]).
    """
    rng = np.random.default_rng(SUBSET_SEED + k)
    m = EPISODES_PER_PROBE
    cols = [[int(p) * m + int(rng.integers(m)) for p in rng.permutation(len(PROBE_NAMES))[:k]] for _ in range(n_test)]
    col = cols[row][0]
    return TRAIN_CONDITIONS[(col // m + col % m) % len(TRAIN_CONDITIONS)]


def draw(results: str, out: str) -> str:
    style()
    truth = {}
    other = at(results, TRUTH_OTHER)
    for f in [at(results, TRUTH)] + ([other] if os.path.exists(other) else []):
        part = load_pt(f)["truth"]
        if set(part) & set(truth):
            raise ValueError(f"{f} repeats conditions")
        truth.update({c: np.asarray(v) for c, v in part.items()})
    runs = {"playread": PLAYREAD_RUNS, "bc": BC_RUNS, "embedding": EMBEDDING_RUNS}
    preds = {name: mean_predictions([at(results, f) for f in files]) for name, files in runs.items()}
    order = sorted(range(len(CONDITIONS)), key=lambda c: CONDITIONS[c])  # by damping, then wind
    for name, P in [("truth", truth), *preds.items()]:
        missing = set(order) - set(P)
        if missing:
            raise ValueError(f"{name}: no predictions for conditions {sorted(missing)}")

    def stack(P):  # [n_test, 9, n_pool]
        return np.stack([P[c] for c in order], 1)

    T = stack(truth)
    A, B, E = (stack(preds[n]) for n in ("playread", "bc", "embedding"))
    n_test = len(T)

    def rho(X, i):
        return spearmanr(T[i].ravel(), X[i].ravel())[0]

    r_ours = np.array([rho(A, i) for i in range(n_test)])
    r_bc = np.array([rho(B, i) for i in range(n_test)])
    r_emb = np.array([rho(E, i) for i in range(n_test)])
    print(f"medians over {n_test} strategies: PlayRead {np.median(r_ours):.3f}  cloning {np.median(r_bc):.3f}  "
          f"embedding {np.median(r_emb):.3f}")  # fmt: skip
    i = int(np.argsort(r_ours - r_bc)[n_test // 2])  # the strategy with the median gap to cloning
    c_rec = recorded_condition(i, n_test)
    print(f"strategy {i}: PlayRead {r_ours[i]:.3f}, cloning {r_bc[i]:.3f}, embedding {r_emb[i]:.3f}; "
          f"recorded condition {c_rec} {CONDITIONS[c_rec]}")  # fmt: skip

    col = np.argsort(-T[i].mean(0))
    rec = order.index(c_rec)
    rows = [rec] + [r for r in range(9) if r != rec]  # the recorded condition first

    def cells(X):
        return X[i][rows][:, col]

    fig = plt.figure(figsize=(5.5, 1.45))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    y0, h = 0.25, 0.47
    xl, xp, wp = 0.140, 0.158, 0.032  # label edge, probe column
    x0, w, gap = 0.228, 0.150, 0.018  # the four maps

    def ry(r):  # figure y of a row centre
        return y0 + h * (1 - (r + 0.5) / 9)

    # y axis, shared: which rows the record covers
    fig.text(xl, ry(0), "recorded", fontsize=F, ha="right", va="center")
    fig.text(xl, y0 + h * 4 / 9, "unrecorded", fontsize=F, ha="right", va="center", linespacing=1.05)
    fig.add_artist(plt.Line2D([xl + 0.006, xl + 0.006], [y0 + 0.004, y0 + h * 8 / 9 - 0.004], color="#555555", lw=0.6))
    # the record: a probe column with one recorded cell
    pa = fig.add_axes([xp, y0, wp, h])
    pa.set_xlim(0, 1)
    pa.set_ylim(8.5, -0.5)
    pa.set_axis_off()
    for r in range(9):
        pa.add_patch(plt.Rectangle((0.0, r - 0.5), 1.0, 1.0, fc="#c8c8c8" if r == 0 else "white", ec="#aaaaaa", lw=0.5))
    for xs in (0.18, 0.42, 0.66):
        pa.add_patch(plt.Rectangle((xs, -0.32), 0.16, 0.64, fc="white", ec="none"))
    pa.add_patch(plt.Rectangle((0.0, -0.5), 1.0, 1.0, fill=False, ec="black", lw=1.1))
    fig.text(xp + wp, 0.981, "record", fontsize=F, fontweight="bold", ha="right", va="top")
    fig.text(xp + wp, 0.869, "1 episode", fontsize=F, ha="right", va="top")
    fig.text(xp + wp, y0 - 0.03, "probe", fontsize=F, ha="right", va="top", linespacing=1.05)
    # the 9 x 100 maps
    panels = [
        ("ground truth", cells(T), None),
        ("PlayRead (ours)", cells(A), r_ours[i]),
        ("BC", cells(B), r_bc[i]),
        ("embedding + readout", cells(E), r_emb[i]),
    ]
    for n, (title, M, r) in enumerate(panels):
        a = fig.add_axes([x0 + n * (w + gap), y0, w, h])
        im = a.imshow(M, aspect="auto", cmap="RdBu", norm=norm, interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.axhline(0.5, color="black", lw=0.7)
        fig.text(a.get_position().x0 + w / 2, 0.869, title, fontsize=F, ha="center", va="top")
        if r is not None:
            a.text(98, 8.3, f"ρ = {r:.2f}", fontsize=F, ha="right", va="center",
                   bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))  # fmt: skip
    fig.text(x0 + w / 2, 0.981, "target", fontsize=F, fontweight="bold", ha="center", va="top")
    fig.text(x0 + (w + gap) + (3 * w + 2 * gap) / 2, 0.981, "zero-shot predictions", fontsize=F, fontweight="bold",
             ha="center", va="top")  # fmt: skip
    fig.text(x0 + (4 * w + 3 * gap) / 2, y0 - 0.03, "100 opponents, sorted by true mean payoff", fontsize=F,
             ha="center", va="top", linespacing=1.05)  # fmt: skip
    cax = fig.add_axes([x0 + 4 * (w + gap) - gap + 0.012, y0, 0.011, h])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["$-$1", "0", "+1"])
    cb.ax.tick_params(labelsize=F, length=2)
    cb.outline.set_visible(False)
    cax.set_xlabel("payoff", fontsize=F, labelpad=4)
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
