"""Appendix figure for the language models in the iterated prisoner's dilemma.

(a) predicted against live score per round for every pair of models, PlayRead and the count table;
(b) predicted against live margin of the opponents constructed against each model, split by whether the
model replays its record.

    python figures/llm.py --results results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import GRID, PLUM, REF, TEAL, F, load_json, parse_args, save, style
from sources import LLM_ANALYSIS, at

NAME = "fig_llm"
NOT_REPLAYED = ("llama3.1-8b", "ministral-8b")  # models that do not replay their record


def draw(results: str, out: str) -> str:
    style(thin_axes=True)
    Z = load_json(at(results, LLM_ANALYSIS))
    fig = plt.figure(figsize=(5.0, 1.45))
    ax1 = fig.add_axes([0.085, 0.24, 0.385, 0.64])
    ax2 = fig.add_axes([0.605, 0.24, 0.385, 0.64])

    pairs = Z["pairs"]
    live = np.array(pairs["live"], float).ravel()
    ok = ~np.isnan(live)
    ax1.plot([0.4, 5.0], [0.4, 5.0], color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax1.plot(np.array(pairs["count"], float).ravel()[ok], live[ok], marker="D", ms=3.5, color=PLUM, ls="none",
             alpha=0.85, zorder=2, label="count table")  # fmt: skip
    ax1.plot(np.array(pairs["reader"], float).ravel()[ok], live[ok], marker="o", ms=4, color=TEAL, ls="none",
             alpha=0.85, zorder=3, label="PlayRead")  # fmt: skip
    ax1.set_xlim(0.4, 5.0)
    ax1.set_ylim(0.4, 5.0)
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_yticks([1, 2, 3, 4, 5])
    ax1.set_xlabel("predicted score per round")
    ax1.set_ylabel("live score per round")
    fig.text(ax1.get_position().x0, 0.91, "(a) model against model", fontsize=F, ha="left", va="bottom")

    written = Z["written"]
    replayed = [d for d in written if d["tag"] not in NOT_REPLAYED]
    other = [d for d in written if d["tag"] in NOT_REPLAYED]
    ax2.plot([-0.3, 5.2], [-0.3, 5.2], color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax2.plot([d["pred"] for d in other], [d["live"] for d in other], marker="o", ms=4.5, mfc="white", mec=TEAL,
             mew=1.1, ls="none", zorder=2, label="does not replay its record")  # fmt: skip
    ax2.plot([d["pred"] for d in replayed], [d["live"] for d in replayed], marker="o", ms=4.5, color=TEAL, ls="none",
             zorder=3, label="replays its record")  # fmt: skip
    ax2.set_xlim(-0.3, 5.2)
    ax2.set_ylim(-0.3, 5.2)
    ax2.set_xticks([0, 1, 2, 3, 4, 5])
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_xlabel("predicted margin")
    ax2.set_ylabel("live margin")
    fig.text(ax2.get_position().x0, 0.91, "(b) constructed opponents", fontsize=F, ha="left", va="bottom")
    for a in (ax1, ax2):
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    ax1.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
    ax2.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
