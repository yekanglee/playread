"""Colours, type and small helpers shared by the figure scripts."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

TEAL, BRICK, BLUE, GOLD, PLUM, SLATE, INK = "#1F6F6F", "#C0574C", "#4C6FB0", "#C9A227", "#7A4FA3", "#8899AA", "#222222"
REF = "#556677"  # reference lines (ceiling, prior, chance)
GRID = "#E3E6EA"
F = 9  # every label, tick and legend is 9 pt

BASE = {
    "font.size": F,
    "axes.labelsize": F,
    "axes.titlesize": F,
    "legend.fontsize": F,
    "xtick.labelsize": F,
    "ytick.labelsize": F,
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
}
THIN_AXES = {"axes.edgecolor": "#666666", "axes.linewidth": 0.6}


def style(thin_axes: bool = False) -> None:
    plt.rcdefaults()
    plt.rcParams.update(BASE | (THIN_AXES if thin_axes else {}))


def load_pt(path: str):
    return torch.load(path, weights_only=False)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def save(fig, out: str, name: str) -> str:
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def parse_args(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--results", default="results", help="root of the released result files")
    p.add_argument("--out", default="figures/pdf")
    return p.parse_args()
