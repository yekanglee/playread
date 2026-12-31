"""Appendix figure: squared action error along the match.

Readers trained on 500 strategies without interactive imitation (mean of three training seeds) and
behavioral cloning, on the states the original visits and on those the inferred policy reaches, held-out
condition 8, 18-episode records.

    python figures/diagnosis.py --results results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from analysis import UNSEEN, closed_loop_error
from common import GOLD, TEAL, parse_args, save, style

NAME = "fig_diagnosis"


def draw(results: str, out: str) -> str:
    style()
    d = closed_loop_error(results)

    def curve(keys):
        return np.mean([np.asarray(d[k]["err"]).mean(0) for k in keys], 0)

    fig = plt.figure(figsize=(4.6, 1.35))
    ax = fig.add_axes([0.11, 0.27, 0.46, 0.66])
    series = [
        ("PlayRead without II, original drives", [f"playread_ts{s}|{UNSEEN}|true" for s in range(3)], TEAL, "-"),
        ("PlayRead without II, inferred drives", [f"playread_ts{s}|{UNSEEN}|clone-det" for s in range(3)], TEAL, "--"),
        ("cloning, original drives", [f"bc|{UNSEEN}|true"], GOLD, "-"),
        ("cloning, inferred drives", [f"bc|{UNSEEN}|clone-det"], GOLD, "--"),
    ]
    for label, keys, c, ls in series:
        e = curve(keys)
        ax.plot(np.arange(len(e)), e, color=c, ls=ls, lw=1.4, label=label)
    ax.set_xlabel("step of the match")
    ax.set_ylabel("squared error")
    ax.set_xlim(0, 99)
    ax.grid(alpha=0.25, lw=0.5)
    h, labels = ax.get_legend_handles_labels()
    fig.legend(h, labels, loc="center left", bbox_to_anchor=(0.60, 0.60), frameon=False, handlelength=1.8,
               labelspacing=0.3)  # fmt: skip
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
