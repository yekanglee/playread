"""Round robins among held-out strategies in which both sides can be inferred policies.

`round_robin` is the estimator of the main table with an arbitrary column player: the row player holds all
n strategies, each repeated over the starts, and every column is one batch. Ground truth plays the
original strategies through `data.hill.matchups`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.data.hill import matchups
from playread.evaluation.metrics import sign_accuracy, spearman
from playread.games.hill import HillPolicy, make_env


def truth_halves(
    population: list[dict],
    ids_a: Sequence[int],
    ids_b: Sequence[int],
    condition: int,
    seeds: tuple[int, int],
    *,
    n_starts: int = 16,
    global_seeds: tuple[int, int] | None = None,
    device: torch.device | str = "cpu",
    chunk: int = 2048,
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    """Ground truth as the mean of two independent halves of `n_starts` starts each.

    Returns the mean [len(ids_a), len(ids_b)] and both halves. `seeds` seed the start positions of each
    half; `global_seeds`, when given, reseed the global generator (the scripted action noise) before it.
    """
    halves = []
    for q in range(2):
        if global_seeds is not None:
            torch.manual_seed(global_seeds[q])
        halves.append(
            matchups(population, ids_a, ids_b, condition, n_starts, seed=seeds[q], device=device, chunk=chunk)
        )
    return (halves[0] + halves[1]) / 2, (halves[0], halves[1])


def round_robin(
    make_row: Callable[[], HillPolicy],
    make_col: Callable[[int, int], HillPolicy],
    n: int,
    condition: int,
    n_starts: int = 8,
    *,
    n_cols: int | None = None,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> Tensor:
    """Mean margin of each of n row strategies over each column strategy [n, n_cols].

    `make_row()` plays a batch of n * n_starts matches with row b playing strategy b % n;
    `make_col(j, batch_size)` plays column strategy j in every row. Starts come from a generator seeded
    with `seed` (default 1000 + condition) and are drawn column after column.
    """
    env = make_env(condition, device=device)
    n_cols = n if n_cols is None else n_cols
    batch = n * n_starts
    out = torch.zeros(n, n_cols)
    generator = torch.Generator(device=device).manual_seed(1000 + condition if seed is None else seed)
    for j in range(n_cols):
        with torch.no_grad():
            margin = env.match(make_row(), make_col(j, batch), batch, hard=True, generator=generator)
        out[:, j] = margin.view(n_starts, n).mean(0).cpu()
    return out


def off_diagonal(x) -> np.ndarray:
    """[n, n] -> [n, n - 1]: every row without its diagonal entry (a strategy against itself)."""
    x = np.asarray(x, float)
    n = x.shape[0]
    return x[~np.eye(n, dtype=bool)].reshape(n, n - 1)


def row_metrics(pred, true) -> dict[str, np.ndarray]:
    """Per-row Spearman, MAE and sign agreement of a round robin over the n - 1 opponents of each row."""
    p, t = off_diagonal(pred), off_diagonal(true)
    return dict(rho=spearman(p, t), mae=np.abs(p - t).mean(1), sign=sign_accuracy(p, t))


class StackedMLPPolicy:
    """n per-strategy MLPs (`baselines.bc.fit_bc` networks) played at once: batch row b uses network b % n."""

    def __init__(self, nets: Sequence[nn.Sequential]):
        linear = [[m for m in net if isinstance(m, nn.Linear)] for net in nets]
        self.weights = [torch.stack([lin[q].weight for lin in linear]).transpose(1, 2).contiguous() for q in range(3)]
        self.biases = [torch.stack([lin[q].bias for lin in linear])[:, None, :] for q in range(3)]
        self.n = len(nets)

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        pass

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        B = s.shape[0]
        x = s.view(B // self.n, self.n, -1).transpose(0, 1)  # [n, copies, F]
        for q in range(3):
            x = torch.baddbmm(self.biases[q], x, self.weights[q])
            if q < 2:
                x = F.gelu(x)
        return x.transpose(0, 1).reshape(B, -1)

    def observe(self, *args) -> None:
        pass
