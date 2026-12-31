"""Figure 3: why PlayRead works, four analyses of the hill game.

(a) accuracy against the length of the record, (b) against the size of the training population, (c) in
each of the nine conditions from one episode, all as the mean Spearman over training seeds read from the
result files of the runs; (d) the action error of readers trained without interactive imitation, on the states the
original visits and on the states the inferred policy reaches when it drives the match.

    python figures/analysis.py --results results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, BRICK, GOLD, GRID, REF, SLATE, TEAL, F, load_pt, parse_args, save, style
from matplotlib.lines import Line2D
from sources import ANALYSIS_RUNS, CLOSED_LOOP_ERROR, at

from playread.games.hill import CONDITIONS, HELDOUT_CONDITIONS

NAME = "fig_analysis"
UNSEEN = 8  # the held-out condition of the main text, damping 0.40 and wind +0.10
# (label, reader in sources.ANALYSIS_RUNS, colour, marker, training strategies); cloning uses no population
SERIES = [
    ("PlayRead", "playread", TEAL, "o", 5000),
    ("ANP reader", "anp", BLUE, "s", 5000),
    ("CNP reader", "cnp", SLATE, "v", 5000),
    ("embedding + readout", "embedding", BRICK, "^", 5000),
    ("behavioral cloning", "bc", GOLD, "D", 500),
]
SIZES = (500, 1500, 5000, 15000)


class Cells:
    """Mean Spearman over the training seeds of a reader, from its result files (one per seed)."""

    def __init__(self, results: str):
        self.results, self.cache = results, {}

    def get(self, reader: str, x: int, k: int, c: int) -> float | None:
        files = ANALYSIS_RUNS.get((reader, x))
        if files is None:
            return None
        rho = []
        for file in files:
            if file not in self.cache:
                self.cache[file] = load_pt(at(self.results, file))
            d = self.cache[file]
            (key,) = [key for key in d if isinstance(key, str) and key.endswith(f"@k{k}")]
            rho.append(float(np.nanmean(np.asarray(d[key][c]["spearman"]))))
        return float(np.mean(rho))


def closed_loop_error(results: str) -> dict:
    """Entries "<reader>|<condition>|<mode>" with the squared action error per match and step.

    Modes: "true", the original drives the match; "clone-det", the inferred policy (mean action) drives it.
    """
    return load_pt(at(results, CLOSED_LOOP_ERROR))


def draw(results: str, out: str) -> str:
    style(thin_axes=True)
    S = Cells(results)
    fig = plt.figure(figsize=(5.5, 1.10))
    W, Y0, H = 0.185, 0.24, 0.60
    X0 = (0.075, 0.305, 0.535, 0.805)
    axs = [fig.add_axes([x, Y0, W, H]) for x in X0]
    for a in axs:
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
    for a in axs[:3]:
        a.set_ylim(0.45, 0.95)
        a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    for a in axs[1:3]:
        a.set_yticklabels([])
    axs[0].set_ylabel("Spearman")

    def title(i, t):
        fig.text(X0[i] + W / 2, 0.90, t, fontsize=F, ha="center", va="bottom")

    # (a) record length, unseen condition
    K = [1, 6, 18]
    for _, key, c, mk, x in SERIES:
        axs[0].plot(range(3), [S.get(key, x, k, UNSEEN) for k in K], "-", color=c, marker=mk, ms=3.4, lw=1.2, zorder=3)
    axs[0].set_xticks(range(3))
    axs[0].set_xticklabels(K)
    axs[0].set_xlim(-0.25, 2.25)
    axs[0].set_xlabel("episodes in the record")
    title(0, "(a) record length")

    # (b) population size, 18 episodes, unseen condition: solid with interactive imitation (II), dotted
    # without, cloning (no population) dashed
    for key, c, ls in [
        ("playread", TEAL, "-"),
        ("playread_no_ii", TEAL, ":"),
        ("anp_no_ii", BLUE, ":"),
        ("cnp_no_ii", SLATE, ":"),
    ]:
        pts = [(x, S.get(key, x, 18, UNSEEN)) for x in SIZES]
        pts = [(x, y) for x, y in pts if y is not None]
        mk = {TEAL: "o", BLUE: "s", SLATE: "v"}[c]
        axs[1].plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=mk, color=c, ms=3.2, lw=1.2, zorder=3)
    axs[1].axhline(S.get("bc", 500, 18, UNSEEN), color=GOLD, lw=1.1, ls="--", zorder=2)
    axs[1].legend(
        handles=[
            Line2D([], [], color=REF, lw=1.2, ls="-", label="with II"),
            Line2D([], [], color=REF, lw=1.2, ls=":", label="without II"),
        ],
        loc="lower right", frameon=False, fontsize=F, handlelength=1.6, handletextpad=0.4, borderaxespad=0.1,
        labelspacing=0.2,
    )  # fmt: skip
    axs[1].set_xscale("log")
    axs[1].set_xlim(400, 20000)
    axs[1].minorticks_off()
    axs[1].set_xticks(list(SIZES))
    axs[1].set_xticklabels(["500", "1.5k", "5k", "15k"])
    axs[1].set_xlabel("training strategies")
    title(1, "(b) population size")

    # (c) the nine conditions from one episode, unseen ones shaded
    order = sorted(range(len(CONDITIONS)), key=lambda c: CONDITIONS[c])
    for i, c in enumerate(order):
        if c in HELDOUT_CONDITIONS:
            axs[2].axvspan(i - 0.5, i + 0.5, color="#000000", alpha=0.07, lw=0)
    for _, key, c, mk, x in SERIES:
        axs[2].plot(range(9), [S.get(key, x, 1, e) for e in order], "-", color=c, marker=mk, ms=2.8, lw=1.0, zorder=3)
    axs[2].set_xticks(range(9))
    axs[2].set_xticklabels([""] * 9)
    axs[2].tick_params(axis="x", length=0)
    axs[2].set_xlim(-0.6, 8.6)
    axs[2].set_xlabel("condition, unseen shaded")
    title(2, "(c) per condition")

    # (d) closed-loop error, readers on 500 strategies without II (mean of seeds 0-2) and cloning, unseen
    # condition, 18 episodes; light bars on the states of the original, dark on those of the inferred policy
    D = closed_loop_error(results)

    def err(key):
        return float(np.asarray(D[key]["err"]).mean())

    diag = [
        ("PlayRead\nno II", np.mean([err(f"playread_ts{s}|{UNSEEN}|true") for s in range(3)]),
         np.mean([err(f"playread_ts{s}|{UNSEEN}|clone-det") for s in range(3)]), TEAL),
        ("cloning", err(f"bc|{UNSEEN}|true"), err(f"bc|{UNSEEN}|clone-det"), GOLD),
    ]  # fmt: skip
    bw = 0.34
    GX = (0.0, 1.35)
    for x, (label, t, o, c) in zip(GX, diag):
        axs[3].bar(x - bw / 2, t, bw, color=c, alpha=0.35, lw=0)
        axs[3].bar(x + bw / 2, o, bw, color=c, lw=0)
        axs[3].text(x + bw / 2, o + 0.012, f"$\\times${o / t:.1f}", color=c, ha="center", va="bottom", fontsize=F)
        print(f"{label!r}: original {t:.3f}  inferred {o:.3f}  ratio {o / t:.2f}")
    axs[3].set_xticks(GX)
    axs[3].set_xticklabels([d[0] for d in diag], linespacing=0.95)
    axs[3].tick_params(axis="x", length=0)
    axs[3].set_xlim(-0.55, 1.9)
    axs[3].set_ylim(0, 0.42)
    axs[3].set_yticks([0, 0.2, 0.4])
    axs[3].set_ylabel("squared error", labelpad=2)
    title(3, "(d) closed-loop error")

    handles = [Line2D([], [], color=c, marker=mk, ms=3.4, lw=1.2, label=label) for label, _, c, mk, _ in SERIES]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.42),
               handlelength=1.6, columnspacing=1.1, handletextpad=0.4)  # fmt: skip
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
