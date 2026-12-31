"""Figure 4: results beyond the main table, hill game.

(a) how much each method overstates the margin of the opponent it constructed, (b) top-1 accuracy at
naming the weakest condition of a strategy from 1 (hollow) and 18 (filled) episodes, (c) the leading cyclic
plane of the round robin among held-out strategies, truth and PlayRead, both sides read from 18 episodes.
Held-out condition 8.

    python figures/results.py --results results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from common import BLUE, BRICK, GOLD, PLUM, SLATE, TEAL, F, load_pt, parse_args, save, style
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from sources import OPPONENT_SEARCH, ROUND_ROBIN, ROUND_ROBIN_PARTS, WEAKEST_CONDITION, at
from write import CONDITION, search_run

NAME = "fig_results"


def cyclic_plane(X: np.ndarray) -> np.ndarray:
    """Leading disc game of the antisymmetric part: z [n, 2] with C_ij ~ z_i x z_j (2-D cross product)."""
    A = (X - X.T) / 2
    r = A.mean(1)
    C = A - (r[:, None] - r[None, :])
    T, Q = scipy.linalg.schur(C, output="real")
    best, bi = 0.0, None
    for i in range(len(T) - 1):
        if abs(T[i + 1, i]) > 1e-12 and abs(T[i, i + 1]) > best:
            best, bi = abs(T[i, i + 1]), i
    b = T[bi, bi + 1]
    q1, q2 = Q[:, bi], Q[:, bi + 1]
    if b < 0:
        q1, q2 = q2, q1
    return np.sqrt(abs(b)) * np.stack([q1, q2], 1)


def rotate_onto(Z: np.ndarray, Zref: np.ndarray) -> np.ndarray:
    """The rotation (no reflection, which would reverse the cycle) that best maps Z onto Zref."""
    U, _, Vt = np.linalg.svd(Z.T @ Zref)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return Z @ R


def draw(results: str, out: str) -> str:
    style()
    fig = plt.figure(figsize=(5.5, 1.25))
    # three equal regions starting at 0, 1/3 and 2/3 of the width; (a) and (b) keep the same room for row names
    RX = (0.0, 0.345, 0.690)
    axA = fig.add_axes([RX[0] + 0.105, 0.24, 0.200, 0.58])
    axW = fig.add_axes([RX[1] + 0.105, 0.24, 0.200, 0.58])
    axB = fig.add_axes([RX[2] + 0.080, 0.24, 0.200, 0.58])

    # (a) predicted on the inferred policy minus realized on the original, per constructed opponent
    rng = np.random.default_rng(0)
    rows = [("PlayRead", "playread", TEAL), ("ANP", "anp", BLUE), ("cloning", "bc", GOLD)]
    for y, (_, reader, c) in zip((2, 1, 0), rows):
        run = search_run(load_pt(at(results, OPPONENT_SEARCH[reader])))
        gap = np.asarray(run["write"]["pred"]) - np.asarray(run["write"]["real"])
        axA.scatter(gap, y + rng.uniform(-0.26, 0.26, len(gap)), s=3, alpha=0.35, color=c, edgecolors="none")
        axA.scatter([gap.mean()], [y], s=34, marker="D", color=c, edgecolors="black", lw=0.6, zorder=4)
        axA.text(1.00, y, f"{gap.mean():+.2f}", va="center", ha="right", fontsize=F, color=c)
    axA.axvline(0, color="black", lw=0.7, ls=":")
    axA.set_xlim(-0.22, 1.02)
    axA.set_ylim(-0.6, 2.6)
    axA.set_xticks([0, 0.3, 0.6])
    axA.set_yticks([2, 1, 0])
    axA.set_yticklabels([r[0] for r in rows], fontsize=F)
    axA.tick_params(axis="y", length=0)
    axA.tick_params(axis="x", labelsize=F)
    axA.set_xlabel("predicted $-$ realized payoff", fontsize=F)
    fig.text(RX[0] + 0.105 + 0.100, 0.93, "(a) constructed opponents", fontsize=F, ha="center", va="bottom")
    axA.spines["left"].set_visible(False)
    axA.grid(axis="x", alpha=0.25, lw=0.5)

    # (b) the weakest condition named from the inferred policy
    W = load_pt(at(results, WEAKEST_CONDITION))

    def top1(label, k):
        for r in W["results"]:
            if r["label"] == label and r["k"] == k:
                return r["all_top1"]["mean"]
        raise KeyError(f"{label} at budget {k}")

    names = [
        ("PlayRead", "PlayRead (II)", TEAL),
        ("ANP", "ANP reader (II)", BLUE),
        ("CNP", "CNP reader (II)", SLATE),
        ("pooled", "pooled in-context embedding (II)", PLUM),
        ("cloning", "behavioral cloning", GOLD),
    ]
    for i, (_, key, c) in enumerate(names):
        y = len(names) - 1 - i
        a, b = top1(key, 1), top1(key, 18)
        axW.plot([a, b], [y, y], color="#C9CED6", lw=1.6, zorder=1)
        axW.plot([a], [y], marker="o", ms=4, mfc="white", mec=c, mew=1.1, ls="none", zorder=3)
        axW.plot([b], [y], marker="o", ms=4.2, color=c, ls="none", zorder=4)
    refs = W["refs"]["all"]
    ceiling = next(r for r in W["results"] if r["k"] == 0)["all_top1"]["mean"]
    lines = (
        (refs["uniform_top1"], "chance", (0, (1, 2))),
        (refs["best_const_top1"], "const.", (0, (1, 2))),
        (ceiling, "ceiling", (0, (4, 3))),
    )
    for v, _, ls in lines:
        axW.axvline(v, color="#556677", lw=0.9, ls=ls, zorder=0)
    top = axW.secondary_xaxis("top")
    top.set_xticks([v for v, _, _ in lines])
    top.set_xticklabels([label for _, label, _ in lines], fontsize=F, color="#556677")
    top.tick_params(length=0, pad=1)
    top.spines["top"].set_visible(False)
    axW.set_yticks(range(len(names)))
    axW.set_yticklabels([n[0] for n in names][::-1], fontsize=F)
    axW.tick_params(axis="y", length=0)
    axW.spines["left"].set_visible(False)
    axW.set_xlim(0.05, 0.85)
    axW.set_xticks([0.2, 0.4, 0.6, 0.8])
    axW.set_ylim(-0.6, len(names) - 0.4)
    axW.tick_params(axis="x", labelsize=F)
    axW.grid(axis="x", alpha=0.25, lw=0.5)
    axW.set_xlabel("top-1 accuracy", fontsize=F)
    fig.text(RX[1] + 0.105 + 0.100, 0.93, "(b) weakest condition", fontsize=F, ha="center", va="bottom")

    # (c) In the leading cyclic plane the cyclic part of the payoff of i against j is z_i x z_j, so each
    # archetype beats the one counterclockwise of it; grey arrows run from winner to loser between the true
    # centres. PlayRead predictions are averaged over three training seeds.
    rr = load_pt(at(results, ROUND_ROBIN))
    arch = np.asarray(rr["archetype"])
    col = {"camper": BRICK, "pusher": BLUE, "orbiter": GOLD}
    off = {"camper": (24, 9), "pusher": (4, -14), "orbiter": (-4, -14)}
    Tm = rr["truth"][CONDITION]["T"].numpy().astype(float)
    P = np.mean([load_pt(at(results, f))["P"].numpy().astype(float) for f in ROUND_ROBIN_PARTS], 0)
    Zt = cyclic_plane(Tm)
    Zp = rotate_onto(cyclic_plane(P), Zt)
    lim = 1.10 * np.abs(np.concatenate([Zt, Zp])).max()
    centre = {}
    for a in ("camper", "pusher", "orbiter"):
        m = arch == a
        axB.scatter(Zp[m, 0], Zp[m, 1], s=2.5, alpha=0.4, color=col[a], edgecolors="none")
        mt, mp = Zt[m].mean(0), Zp[m].mean(0)
        centre[a] = mt
        axB.scatter(*mt, s=60, facecolors="none", edgecolors=col[a], lw=1.3, zorder=3)
        axB.scatter(*mp, s=18, color=col[a], edgecolors="black", lw=0.5, zorder=4)
        axB.annotate(a, mp, textcoords="offset points", xytext=off[a], fontsize=F, color=col[a], ha="center",
                     va="center")  # fmt: skip
    for w, loser in (("camper", "orbiter"), ("orbiter", "pusher"), ("pusher", "camper")):
        arrow = FancyArrowPatch(centre[w], centre[loser], connectionstyle="arc3,rad=0.28", arrowstyle="-|>",
                                mutation_scale=7, color="0.45", lw=0.8, shrinkA=7, shrinkB=7, zorder=2)  # fmt: skip
        axB.add_patch(arrow)
    axB.set_xlim(-lim, lim)
    axB.set_ylim(-lim, lim)
    axB.set_aspect("equal", adjustable="box")
    axB.set_xticks([])
    axB.set_yticks([])
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)
    axB.spines["left"].set_color("0.6")
    axB.spines["bottom"].set_color("0.6")
    axB.set_xlabel("cyclic axis 1", fontsize=F, labelpad=2)
    axB.set_ylabel("cyclic axis 2", fontsize=F, labelpad=2)
    fig.text(RX[2] + 0.080 + 0.100, 0.93, "(c) round-robin structure", fontsize=F, ha="center", va="bottom")
    axB.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="none", mec="0.35", mew=1.3, ms=7, label="truth"),
            Line2D([], [], marker="o", ls="", mfc="0.35", mec="black", mew=0.5, ms=4.5, label="predicted"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=F, handletextpad=0.1,
        columnspacing=0.9, borderaxespad=0.0,
    )  # fmt: skip
    return save(fig, out, NAME)


if __name__ == "__main__":
    a = parse_args(__doc__)
    draw(a.results, a.out)
