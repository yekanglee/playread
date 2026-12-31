"""Hodge and Schur decomposition of antisymmetric payoff matrices (Balduzzi et al., 2018, 2019).

An antisymmetric A splits orthogonally into a transitive part G_ij = r_i - r_j, with r the row means (the
least-squares gradient flow on the complete graph), and a cyclic part C = A - G with C 1 = 0. C is normal,
so its real Schur form is block diagonal with 2 x 2 rotation blocks. The p-th block's plane is spanned by
the p-th pair of singular vectors; in an orthonormal basis Q of it, oriented so that
Q^T C Q = [[0, b], [-b, 0]] with b > 0, the disc-game embedding Z = sqrt(b) Q gives C_ij ~ z_i^T J z_j.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import schur
from scipy.stats import spearmanr

J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
ARCHETYPE_ORDER = ("camper", "pusher", "orbiter")
PLANTED_CYCLE = (("pusher", "camper"), ("orbiter", "pusher"), ("camper", "orbiter"))  # (winner, loser)


def hodge(a, n_planes: int = 3) -> dict:
    """Ratings r, transitive part G, cyclic part C, their energy shares, the singular values of C and the
    leading disc-game planes of an antisymmetric matrix."""
    a = np.asarray(a, float)
    if np.abs(a + a.T).max() >= 1e-9:
        raise ValueError("hodge() needs an antisymmetric matrix")
    r = a.mean(1)
    G = r[:, None] - r[None, :]
    C = a - G
    E, Et, Ec = (a**2).sum(), (G**2).sum(), (C**2).sum()
    U, s, _ = np.linalg.svd(C)
    planes = []
    for p in range(n_planes):
        Q = U[:, 2 * p : 2 * p + 2].copy()
        B = Q.T @ C @ Q
        if B[0, 1] < 0:
            Q = Q[:, ::-1].copy()
            B = Q.T @ C @ Q
        b = B[0, 1]
        planes.append(
            dict(
                Q=Q,
                b=float(b),
                Z=np.sqrt(max(b, 0.0)) * Q,
                block_err=float(np.abs(B - b * J2).max()),
                D=b * Q @ J2 @ Q.T,
            )
        )
    return dict(
        r=r,
        G=G,
        C=C,
        energy=float(E),
        trans=float(Et / E),
        cyc=float(Ec / E),
        cross=float((G * C).sum() / E),
        sv=s,
        planes=planes,
        disc_share=[float(2 * s[2 * p] ** 2 / E) for p in range(n_planes)],
    )


def schur_blocks(c: np.ndarray) -> np.ndarray:
    """Magnitudes of the 2 x 2 blocks of the real Schur form of c, in decreasing order."""
    Tm, _ = schur(c, output="real")
    n = c.shape[0]
    out = []
    i = 0
    while i < n - 1:
        if abs(Tm[i + 1, i]) > 1e-12 * max(1.0, np.abs(Tm).max()):
            out.append(np.sqrt(abs(Tm[i, i + 1] * Tm[i + 1, i])))
            i += 2
        else:
            i += 1
    return np.sort(np.array(out))[::-1]


def plane_alignment(q1: np.ndarray, q2: np.ndarray) -> dict:
    """Cosines and angles of the principal angles between two subspaces, and their mean squared cosine."""
    c = np.clip(np.linalg.svd(q1.T @ q2, compute_uv=False), 0.0, 1.0)
    return dict(cos=c, deg=np.degrees(np.arccos(c)), subspace_corr=float((c**2).mean()))


def frobenius_cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def archetype_plane(z: np.ndarray, archetype: np.ndarray) -> dict:
    """Archetype means in a disc-game plane z [n, 2].

    Returns their angles relative to the camper mean, the disc value between the means of every planted
    (winner, loser) pair (positive when the winner beats the loser in this plane), whether all planted
    wins hold, and the share of the plane's energy carried by the archetype means.
    """
    m = {a: z[archetype == a].mean(0) for a in ARCHETYPE_ORDER}
    angle = {a: float(np.degrees(np.arctan2(m[a][1], m[a][0]))) for a in ARCHETYPE_ORDER}
    relative = {a: float((angle[a] - angle["camper"]) % 360.0) for a in ARCHETYPE_ORDER}
    disc = {f"{w}>{l}": float(m[w] @ J2 @ m[l]) for w, l in PLANTED_CYCLE}
    between = float(sum((archetype == a).sum() * (m[a] ** 2).sum() for a in ARCHETYPE_ORDER) / max((z**2).sum(), 1e-30))
    return dict(
        angle_rel_camper=relative, disc=disc, planted=bool(all(v > 0 for v in disc.values())), between_share=between
    )


def archetype_blocks(a, archetype: np.ndarray) -> np.ndarray:
    """Mean margin of each archetype (row) over each archetype (column), diagonal entries excluded."""
    a = np.asarray(a, float)
    off = ~np.eye(a.shape[0], dtype=bool)
    return np.array(
        [
            [
                a[np.ix_(archetype == r, archetype == c)][off[np.ix_(archetype == r, archetype == c)]].mean()
                for c in ARCHETYPE_ORDER
            ]
            for r in ARCHETYPE_ORDER
        ]
    )


def compare_decompositions(dp: dict, dt: dict) -> dict:
    """Agreement of a predicted decomposition dp with the true one dt."""
    al = plane_alignment(dp["planes"][0]["Q"], dt["planes"][0]["Q"])
    al12 = plane_alignment(
        np.hstack([dp["planes"][0]["Q"], dp["planes"][1]["Q"]]), np.hstack([dt["planes"][0]["Q"], dt["planes"][1]["Q"]])
    )
    return dict(
        rating_spearman=float(spearmanr(dp["r"], dt["r"])[0]),
        plane_cos=al["cos"],
        plane_deg=al["deg"],
        plane_corr=al["subspace_corr"],
        plane12_corr=al12["subspace_corr"],
        disc1_cos=frobenius_cosine(dp["planes"][0]["D"], dt["planes"][0]["D"]),
        cyclic_cos=frobenius_cosine(dp["C"], dt["C"]),
        transitive_cos=frobenius_cosine(dp["G"], dt["G"]),
    )
