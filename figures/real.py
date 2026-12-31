"""Figure 5: the domains beyond the hill game.

Overcooked: (a) Spearman across 100 partners and (b) soups lost by the chosen partner, against the number of
recorded games. (c) Language models in the iterated prisoner's dilemma: a bar per method for the mean over
the six models and a dot per model.

    python figures/real.py --results results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, BRICK, GOLD, GRID, PLUM, REF, TEAL, F, load_json, parse_args, save, style
from matplotlib.lines import Line2D
from sources import LLM_BASELINES, OVERCOOKED, at

NAME = "fig_real"
SERIES = [
    ("playread-mt", "PlayRead", TEAL, "o"),
    ("anp_nodag", "ANP reader", BLUE, "s"),
    ("embed", "embedding + readout", BRICK, "^"),
    ("bc-selected", "behavioral cloning", GOLD, "D"),
]
MODELS = ("glm4-9b", "qwen3-14b", "qwen3-8b", "gemma2-9b", "ministral-8b", "llama3.1-8b")
GAMES = (1, 2, 4, 8)


def draw(results: str, out: str) -> str:
    style(thin_axes=True)
    A = load_json(at(results, OVERCOOKED))
    fig = plt.figure(figsize=(5.5, 1.25))
    axA = fig.add_axes([0.080, 0.24, 0.215, 0.60])
    axB = fig.add_axes([0.405, 0.24, 0.215, 0.60])
    axC = fig.add_axes([0.730, 0.24, 0.215, 0.60])
    for a, key, ylabel, title in (
        (axA, "rho", "Spearman", "(a) ranking partners"),
        (axB, "regret", "soups lost per game", "(b) choosing a partner"),
    ):
        for m, label, c, mk in SERIES:
            ys = [A[m][str(k)][key]["all"][0] for k in GAMES]
            a.plot(range(4), ys, "-", color=c, marker=mk, ms=3.6, lw=1.3, label=label, zorder=3)
        for m, label, ls in (("ceiling", "ceiling", (0, (4, 3))), ("no-read prior", "prior", (0, (1, 2)))):
            y = A[m]["1"][key]["all"][0]
            a.axhline(y, color=REF, lw=0.9, ls=ls, zorder=1)
            above = (key == "rho") == (m == "ceiling")
            a.text(3.1, y + (0.004 if key == "rho" else 0.02) * (1 if above else -1), label, color=REF, ha="right",
                   va="bottom" if above else "top", fontsize=F)  # fmt: skip
        a.set_xticks(range(4))
        a.set_xticklabels(GAMES)
        a.set_xlabel("recorded games")
        a.set_ylabel(ylabel)
        a.set_xlim(-0.2, 3.15)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        p = a.get_position()
        fig.text(p.x0 + p.width / 2, 0.90, title, fontsize=F, ha="center", va="bottom")
    axA.set_ylim(0.66, 0.92)
    axA.set_yticks([0.7, 0.8, 0.9])
    axB.set_ylim(0.15, 1.3)
    axB.set_yticks([0.4, 0.8, 1.2])

    # (c) PlayRead and the count table from the reference entries of the merged file, the other two readers
    # from their own entries
    E = load_json(at(results, LLM_BASELINES))
    ref = E["reference"]
    columns = [(ref["\\ours (memory tuned)"], TEAL, "o"), (E["anp"], BLUE, "s"), (ref["count table"], PLUM, "D"),
               (E["embed"], BRICK, "^")]  # fmt: skip
    rng = np.random.default_rng(1)
    for x, (d, c, mk) in enumerate(columns):
        ys = np.array([d["per"][m] for m in MODELS])
        axC.bar(x, ys.mean(), 0.62, color=c, alpha=0.30, edgecolor=c, lw=1.0, zorder=2)
        axC.scatter(x + rng.uniform(-0.17, 0.17, len(ys)), ys, s=13, marker=mk, color=c, edgecolors="none", zorder=3)
    axC.set_xticks([])
    axC.set_xlim(-0.55, 3.55)
    axC.set_ylim(0.5, 1.0)
    axC.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_ylabel("Spearman")
    axC.set_xlabel("mean over six models", labelpad=15.5)
    axC.grid(axis="y", color=GRID, lw=0.6)
    axC.set_axisbelow(True)
    p = axC.get_position()
    fig.text(p.x0 + p.width / 2, 0.90, "(c) language models", fontsize=F, ha="center", va="bottom")
    handles, labels = axA.get_legend_handles_labels()
    count = Line2D([], [], marker="D", ls="", color=PLUM, ms=4, label="count table")
    fig.legend(handles + [count], labels + ["count table"], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.30), handlelength=1.4, columnspacing=0.8, handletextpad=0.3)  # fmt: skip
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
