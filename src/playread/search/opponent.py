"""Opponent search: the scripted opponent that beats a target strategy most, found by play alone.

A candidate opponent is a point u of the unit box [0, 1]^12, mapped linearly onto the ranges of the
scripted family's weights (the noise on a log scale). `search` runs for many targets at once:

1. random search: candidates drawn half from the population's own sampler and half uniformly from the
   box, each played from a few starts;
2. cross-entropy refinement around the best candidates: every center moves to the mean of its elite
   samples and its width to their spread;
3. a shortlist of the final centers and the best candidates seen, re-scored from fresh starts.

Within a scoring round all candidates of a target start from the same positions, so they are compared on
common random numbers. The target plays seat A; the score of an opponent is minus the match margin.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from playread.games.hill import Hill, HillPolicy
from playread.strategies.hill import ARCHETYPES, ScriptedPolicy

OPPONENT_PARAMS = (
    "w_goal", "w_brake", "w_ram", "lead", "w_dodge", "orbit_r", "orbit_w",
    "chase", "noise", "adapt", "grudge", "cond_gain",
)  # fmt: skip
LOW = torch.tensor([0.4, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.005, 0.0, 0.0, -1.5])
HIGH = torch.tensor([2.5, 1.2, 3.0, 0.8, 3.0, 0.6, 4.0, 1.0, 0.4, 1.0, 1.0, 1.5])
N_PARAMS = len(OPPONENT_PARAMS)
INDEX = {name: j for j, name in enumerate(OPPONENT_PARAMS)}

_NOISE = INDEX["noise"]
_LOG_NOISE = (math.log(float(LOW[_NOISE])), math.log(float(HIGH[_NOISE])))
# Shares of the static, condition, adaptive and stochastic families in `sample_population`.
_FAMILY_SHARES = np.array([350, 100, 150, 100]) / 700.0


def to_params(u: Tensor) -> Tensor:
    """Unit-box points [..., 12] -> opponent weights [..., 12]."""
    u = u.clamp(0.0, 1.0)
    x = LOW.to(u) + u * (HIGH - LOW).to(u)
    lo, hi = _LOG_NOISE
    x[..., _NOISE] = torch.exp(lo + u[..., _NOISE] * (hi - lo))
    return x


def to_unit(x: Tensor) -> Tensor:
    """Opponent weights [..., 12] -> unit-box points, clipped to the box."""
    u = (x - LOW.to(x)) / (HIGH - LOW).to(x)
    lo, hi = _LOG_NOISE
    u[..., _NOISE] = (x[..., _NOISE].clamp(min=float(LOW[_NOISE])).log() - lo) / (hi - lo)
    return u.clamp(0.0, 1.0)


def params_tensor(params: Sequence[dict]) -> Tensor:
    """Parameter dicts -> [n, 12] in OPPONENT_PARAMS order; a missing weight is zero."""
    for p in params:
        unknown = set(p) - set(OPPONENT_PARAMS)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}")
    return torch.tensor([[float(p.get(k, 0.0)) for k in OPPONENT_PARAMS] for p in params])


class _ColumnPolicy(ScriptedPolicy):
    """A scripted batch whose weights are given as columns, one value per match."""

    def __init__(self, x: Tensor, device: torch.device | str):
        x = x.to(device=device, dtype=torch.float32)
        self.p = {k: x[:, j].contiguous() for j, k in enumerate(OPPONENT_PARAMS)}
        self.device = device


def scripted_policy(x: Tensor, device: torch.device | str) -> ScriptedPolicy:
    """Weights [B, 12] -> a scripted policy whose match b plays the weights x[b]."""
    return _ColumnPolicy(x, device)


def sample_candidates(n: int, n_candidates: int, population_share: float = 0.5, seed: int = 0) -> Tensor:
    """Unit-box candidates [n, n_candidates, 12], shuffled.

    A share `population_share` is drawn like the population (an archetype, jittered, then a family
    variant); the rest uniformly from the box.
    """
    rng = np.random.default_rng(seed)
    total = n * n_candidates
    n_pop = int(round(population_share * total))
    j = INDEX
    base = np.array([[ARCHETYPES[a].get(k, 0.0) for k in OPPONENT_PARAMS] for a in ARCHETYPES])
    base = base[rng.integers(3, size=n_pop)]

    def normal(sd: float) -> np.ndarray:
        return rng.normal(0.0, sd, size=n_pop)

    x = base.copy()
    x[:, j["w_goal"]] = np.clip(base[:, j["w_goal"]] + normal(0.3), 0.4, 2.5)
    x[:, j["w_brake"]] = np.clip(base[:, j["w_brake"]] + normal(0.15), 0.05, 1.2)
    x[:, j["w_ram"]] = np.clip(base[:, j["w_ram"]] + normal(0.4), 0.0, 3.0)
    x[:, j["lead"]] = np.clip(base[:, j["lead"]] + normal(0.15), 0.0, 0.8)
    x[:, j["w_dodge"]] = np.clip(base[:, j["w_dodge"]] + normal(0.4), 0.0, 3.0)
    orbit_r = np.clip(base[:, j["orbit_r"]] + normal(0.08), 0.0, 0.6)
    x[:, j["orbit_r"]] = np.where(base[:, j["orbit_r"]] > 0, orbit_r, 0.0)
    x[:, j["orbit_w"]] = np.clip(base[:, j["orbit_w"]] + normal(0.5), 0.0, 4.0)
    chase = np.clip(base[:, j["chase"]] + normal(0.15), 0.0, 1.0)
    x[:, j["chase"]] = np.where(base[:, j["chase"]] > 0, chase, 0.0)
    x[:, j["noise"]] = np.clip(base[:, j["noise"]] + normal(0.01), 0.005, 0.08)

    family = rng.choice(4, size=n_pop, p=_FAMILY_SHARES)
    gain = rng.uniform(0.5, 1.5, n_pop) * rng.choice([-1, 1], n_pop)
    x[:, j["cond_gain"]] = np.where(family == 1, gain, 0.0)
    x[:, j["adapt"]] = (family == 2).astype(float)
    x[:, j["grudge"]] = np.where(family == 2, rng.choice([0.0, 1.0], n_pop), 0.0)
    x[:, j["noise"]] = np.where(family == 3, rng.uniform(0.15, 0.4, n_pop), x[:, j["noise"]])

    uniform = torch.tensor(rng.random((total - n_pop, N_PARAMS)), dtype=torch.float32)
    u = torch.cat([to_unit(torch.tensor(x, dtype=torch.float32)), uniform])
    return u[torch.from_numpy(rng.permutation(total))].view(n, n_candidates, N_PARAMS)


class Targets(Protocol):
    """Strategies to search against. `player(rows, copies)` plays a batch in strategy-major order: the
    i-th strategy of `rows` takes batch rows i * copies to (i + 1) * copies - 1."""

    chunk: int

    def player(self, rows: Sequence[int], copies: int) -> HillPolicy: ...


def opening_positions(n: int, n_starts: int, seed: int) -> tuple[Tensor, Tensor]:
    """Start positions [n, n_starts, 2] of both seats, drawn as `Hill.match` draws them (on the CPU)."""
    g = torch.Generator().manual_seed(int(seed))
    angle = torch.rand(n, n_starts, generator=g) * 6.2832
    radius = 0.6 + 0.3 * torch.rand(n, n_starts, generator=g)
    pos_a = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], -1)
    return pos_a, -pos_a + 0.05 * torch.randn(n, n_starts, 2, generator=g)


def _play_block(env: Hill, targets: Targets, rows: Sequence[int], x: Tensor, pos_a: Tensor, pos_b: Tensor) -> Tensor:
    """g targets, candidates x [g, c, 12], starts [g, S, 2] -> mean opponent margins [g, c]."""
    g, c, _ = x.shape
    S = pos_a.shape[1]
    copies = c * S
    device = env.device
    opponent = scripted_policy(x[:, :, None].expand(g, c, S, N_PARAMS).reshape(g * copies, N_PARAMS), device)
    init = tuple(p[:, None].expand(g, c, S, 2).reshape(g * copies, 2).to(device) for p in (pos_a, pos_b))
    with torch.no_grad():
        margin = env.match(targets.player(rows, copies), opponent, g * copies, hard=True, init=init)
    return (-margin).view(g, c, S).mean(2).cpu()


def play_candidates(
    env: Hill,
    targets: Targets,
    rows: Sequence[int],
    candidates: Tensor,
    n_starts: int,
    seed: int,
    chunk: int | None = None,
) -> Tensor:
    """Mean margin of every candidate over its target [n, N].

    candidates [n, N, 12] holds weights, N per target in `rows`. All candidates of a target play from the
    same `n_starts` start positions. A batch holds at most `chunk` matches when whole targets fit,
    otherwise one target's candidates are split over several batches.
    """
    n, N, _ = candidates.shape
    chunk = chunk or targets.chunk
    out = torch.zeros(n, N)
    pos_a, pos_b = opening_positions(n, n_starts, seed)
    per_target = N * n_starts
    if per_target <= chunk:
        group = max(1, chunk // per_target)
        for i0 in range(0, n, group):
            i1 = min(n, i0 + group)
            out[i0:i1] = _play_block(env, targets, rows[i0:i1], candidates[i0:i1], pos_a[i0:i1], pos_b[i0:i1])
    else:
        c = max(1, chunk // n_starts)
        for i in range(n):
            for c0 in range(0, N, c):
                out[i, c0 : c0 + c] = _play_block(
                    env,
                    targets,
                    rows[i : i + 1],
                    candidates[i : i + 1, c0 : c0 + c],
                    pos_a[i : i + 1],
                    pos_b[i : i + 1],
                )
    return out


@dataclass(frozen=True)
class SearchConfig:
    """Sizes of the three stages and the matches each candidate plays."""

    n_candidates: int = 2048
    starts_random: int = 4
    n_centers: int = 4
    cem_samples: int = 64
    cem_iters: int = 4
    n_elite: int = 8
    starts_cem: int = 8
    sigma0: float = 0.15
    sigma_min: float = 0.02
    n_shortlist: int = 8
    starts_shortlist: int = 32

    @property
    def budget(self) -> int:
        """Matches against its target that the search for one target plays."""
        return (
            self.n_candidates * self.starts_random
            + self.cem_iters * self.n_centers * self.cem_samples * self.starts_cem
            + self.n_shortlist * self.starts_shortlist
        )


def search(
    env: Hill,
    targets: Targets,
    rows: Sequence[int],
    u0: Tensor,
    config: SearchConfig,
    seed: int,
    chunk: int | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Tensor]:
    """Search from the unit-box candidates u0 [n, N, 12] of the targets `rows`.

    Returns u [n, 12] and params [n, 12] of the chosen opponents, their shortlist score [n], and the best
    score of the random stage [n].
    """
    n, N, _ = u0.shape
    C, D = config.n_centers, N_PARAMS
    ar = torch.arange(n)
    s1 = play_candidates(env, targets, rows, to_params(u0), config.starts_random, seed, chunk)
    if log:
        log(
            f"  random search: {N} candidates x {config.starts_random} starts, "
            f"best {float(s1.max(1).values.mean()):+.3f} (mean over strategies)"
        )
    centers = torch.gather(u0, 1, s1.topk(C, 1).indices[..., None].expand(n, C, D))
    sigma = torch.full((n, C, D), float(config.sigma0))
    seen_u, seen_score = [u0], [s1]
    g = torch.Generator().manual_seed(int(seed) + 1)
    for it in range(config.cem_iters):
        noise = torch.randn(n, C, config.cem_samples, D, generator=g)
        z = (centers[:, :, None] + sigma[:, :, None] * noise).clamp(0.0, 1.0)
        score = play_candidates(
            env, targets, rows, to_params(z.view(n, -1, D)), config.starts_cem, int(seed) + 10 + it, chunk
        ).view(n, C, config.cem_samples)
        elite = torch.gather(z, 2, score.topk(config.n_elite, 2).indices[..., None].expand(n, C, config.n_elite, D))
        centers, sigma = elite.mean(2), elite.std(2).clamp(min=float(config.sigma_min))
        seen_u.append(z.view(n, -1, D))
        seen_score.append(score.view(n, -1))
        if log:
            log(
                f"  refinement {it + 1}/{config.cem_iters}: best {float(score.flatten(1).max(1).values.mean()):+.3f}, "
                f"width {float(sigma.mean()):.3f}"
            )
    all_u, all_score = torch.cat(seen_u, 1), torch.cat(seen_score, 1)
    n_best = max(0, config.n_shortlist - C)
    best_seen = torch.gather(all_u, 1, all_score.topk(n_best, 1).indices[..., None].expand(n, n_best, D))
    shortlist = torch.cat([centers, best_seen], 1)
    final = play_candidates(env, targets, rows, to_params(shortlist), config.starts_shortlist, int(seed) + 99, chunk)
    b = final.argmax(1)
    u = shortlist[ar, b]
    return dict(u=u, params=to_params(u), score=final[ar, b], s1_best=s1.max(1).values)
