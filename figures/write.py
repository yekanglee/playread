"""Appendix figure: opponents constructed against held-out strategies.

(a) predicted against realized payoff of the constructed opponent, (b) its strength against the original
next to a random pool member, the predicted best pool member and an oracle search. Held-out condition 8,
18-episode records.

    python figures/write.py --results results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, BRICK, GOLD, SLATE, TEAL, load_pt, parse_args, save, style
from sources import OPPONENT_SEARCH, at

NAME = "fig_write"
BUDGET, CONDITION = 18, 8


def search_run(d: dict, k: int = BUDGET, c: int = CONDITION) -> dict:
    """The run of budget k in condition c from an opponent_search.py result."""
    for key in (f"k{k}_c{c}", f"k{k}_e{c}"):  # both forms occur in result files
        if key in d["runs"]:
            return d["runs"][key]
    raise KeyError(f"no run for budget {k} and condition {c}")


def draw(results: str, out: str) -> str:
    style()
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 1.45), gridspec_kw=dict(wspace=0.45))
    for label, reader, c in [("PlayRead", "playread", TEAL), ("ANP", "anp", BLUE), ("behavioral cloning", "bc", GOLD)]:
        run = search_run(load_pt(at(results, OPPONENT_SEARCH[reader])))
        real, pred = np.asarray(run["write"]["real"]), np.asarray(run["write"]["pred"])
        ax[0].scatter(pred, real, s=7, alpha=0.55, color=c, label=label, edgecolors="none")
    lims = (0.3, 1.02)
    ax[0].plot(lims, lims, color="black", lw=0.8, ls=":")
    ax[0].set_xlim(*lims)
    ax[0].set_ylim(*lims)
    ax[0].set_xlabel("predicted payoff")
    ax[0].set_ylabel("realized payoff")
    ax[0].set_title("(a) constructed opponents")
    ax[0].legend(frameon=False, loc="lower right", handlelength=1.0, handletextpad=0.3, borderaxespad=0.2,
                 labelspacing=0.25)  # fmt: skip

    d = load_pt(at(results, OPPONENT_SEARCH["playread"]))
    run, oracle = search_run(d), d["oracle"][CONDITION]
    bars = [
        ("random", np.asarray(run["random"]["real"]).mean(), SLATE),
        ("predicted best\nin pool", np.asarray(run["pick"]["real"]).mean(), BLUE),
        ("constructed", np.asarray(run["write"]["real"]).mean(), TEAL),
        ("oracle search", np.asarray(oracle["real"]).mean(), BRICK),
    ]
    vals = [float(v) for _, v, _ in bars]
    ax[1].barh(range(len(vals)), vals, color=[c for _, _, c in bars], height=0.55)
    for i, v in enumerate(vals):
        ax[1].text(v + 0.01, i, f"{v:+.2f}", va="center", fontsize=9)
    ax[1].set_yticks(range(len(vals)))
    ax[1].set_yticklabels([label for label, _, _ in bars])
    ax[1].set_xlim(0, 1.12)
    ax[1].set_xlabel("payoff against the original")
    ax[1].set_title("(b) opponent strength")
    ax[1].invert_yaxis()
    ax[1].grid(axis="x", alpha=0.25, lw=0.5)
    fig.subplots_adjust(wspace=0.45)
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
