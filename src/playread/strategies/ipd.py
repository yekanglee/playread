"""Strategies for the iterated prisoner's dilemma: the probe panel and a synthetic training population.

The synthetic strategies are programs from seven families, one parameter row per strategy. All
families are evaluated in parallel and selected by `family`:

    MEM     memory-n (n = 0..3): P(D | last n joint moves), separate opening probabilities for t < n
    FSM     Moore machine with up to 8 states: P(D | state), next state = trans[state, joint move]
    RATE    P(D) = p_hi if the opponent's defection rate over the last w turns (w = 0: all) exceeds a
            threshold (mode 0), or if its defections exceed one's own by more than an integer (mode 1);
            else p_lo
    GRUDGE  memory-1 table tab1 until the opponent's defections since the last reset reach k, then tab2;
            with forgiveness f > 0 back to tab1 (count reset) after f consecutive opponent cooperations
    CYCLE   periodic pattern of length 1..6; optionally P(D) = react after an opponent defection
    TIME    memory-1 table tabA before turn t0 and tabB from t0 on (endgame: tabB defects, t0 near the end)
    PROBER  fixed opening for j turns, then tabX if the opponent never defected in turns 1..j-1, else tabY

Every strategy then flips its move with probability eps (0 for most). A table entry is deterministic with
a per-strategy probability, otherwise uniform; deterministic entries defect with a per-strategy propensity.
"""

from __future__ import annotations

import torch
from torch import Tensor

from playread.games.ipd import TURNS

# The probe panel: six Axelrod library strategies whose matches form a strategy's record.
PROBES = ("Cooperator", "Defector", "Tit For Tat", "Random", "Grudger", "Alternator")

FAMILIES = ("MEM", "FSM", "RATE", "GRUDGE", "CYCLE", "TIME", "PROBER")
FAMILY_P = (0.30, 0.20, 0.10, 0.12, 0.06, 0.10, 0.12)
MAX_STATES = 8

Population = dict[str, Tensor]


def _empty(n: int) -> Population:
    def z(*s):
        return torch.zeros(n, *s)

    def zi(*s):
        return torch.zeros(n, *s, dtype=torch.long)

    return dict(
        family=zi(),
        eps=z(),
        mem_n=zi(),
        mem_tab=z(64),
        mem_open=z(3),
        fsm_out=z(MAX_STATES),
        fsm_trans=zi(MAX_STATES, 4),
        rate_w=zi(),
        rate_mode=zi(),
        rate_thr=z(),
        rate_lo=z(),
        rate_hi=z(),
        rate_open=z(),
        gr_tab1=z(4),
        gr_tab2=z(4),
        gr_open=z(),
        gr_k=torch.ones(n, dtype=torch.long),
        gr_f=zi(),
        cy_pat=z(6),
        cy_L=torch.ones(n, dtype=torch.long),
        cy_has=z(),
        cy_react=z(),
        tm_tabA=z(4),
        tm_tabB=z(4),
        tm_open=z(),
        tm_t0=torch.ones(n, dtype=torch.long),
        pr_j=torch.full((n,), 2, dtype=torch.long),
        pr_pat=z(5),
        pr_tabX=z(4),
        pr_tabY=z(4),
    )


def sample_population(n: int, seed: int = 0) -> Population:
    """n random synthetic strategies."""
    g = torch.Generator().manual_seed(seed)

    def U(*s):
        return torch.rand(*s, generator=g)

    def RI(lo, hi, *s):
        return torch.randint(lo, hi, s, generator=g)

    P = _empty(n)
    P["family"] = torch.multinomial(torch.tensor(FAMILY_P), n, replacement=True, generator=g)
    det = torch.where(U(n) < 0.5, torch.ones(n), 0.3 + 0.7 * U(n))  # share of deterministic entries
    prop = 0.05 + 0.8 * U(n) ** 1.5  # defect propensity of deterministic entries (mean 0.37)

    def probs(*shape):
        s = (n,) + shape
        ex = (-1,) + (1,) * len(shape)
        d = U(*s) < det.view(ex)
        return torch.where(d, (U(*s) < prop.view(ex)).float(), U(*s))

    P["eps"] = torch.where(U(n) < 0.75, torch.zeros(n), 0.12 * U(n))
    P["mem_n"] = torch.multinomial(torch.tensor([0.1, 0.35, 0.35, 0.2]), n, replacement=True, generator=g)
    P["mem_tab"] = probs(64)
    P["mem_open"] = probs(3)
    k = RI(1, MAX_STATES + 1, n)
    P["fsm_out"] = probs(MAX_STATES)
    P["fsm_trans"] = (U(n, MAX_STATES, 4) * k.view(-1, 1, 1)).long().clamp(max=MAX_STATES - 1)  # states < k
    P["rate_w"] = torch.tensor([0, 3, 5, 10, 20])[RI(0, 5, n)]
    P["rate_mode"] = (U(n) < 0.3).long()
    P["rate_thr"] = torch.where(P["rate_mode"] == 0, 0.6 * U(n), RI(0, 4, n).float())
    P["rate_lo"] = probs()
    P["rate_hi"] = probs()
    P["rate_open"] = probs()
    P["gr_tab1"] = probs(4)
    P["gr_tab2"] = torch.where(U(n, 1) < 0.5, torch.ones(n, 4), probs(4))
    P["gr_open"] = probs()
    P["gr_k"] = RI(1, 6, n)
    P["gr_f"] = torch.where(U(n) < 0.5, torch.zeros(n, dtype=torch.long), RI(2, 11, n))
    P["cy_pat"] = probs(6)
    P["cy_L"] = RI(1, 7, n)
    P["cy_has"] = (U(n) < 0.5).float()
    P["cy_react"] = torch.where(U(n) < 0.5, torch.ones(n), U(n))
    P["tm_tabA"] = probs(4)
    P["tm_open"] = probs()
    endgame = U(n) < 0.5
    P["tm_tabB"] = torch.where(endgame.view(-1, 1), torch.ones(n, 4), probs(4))
    P["tm_t0"] = torch.where(endgame, TURNS - RI(1, 11, n), RI(1, TURNS, n))
    P["pr_j"] = RI(2, 6, n)
    P["pr_pat"] = probs(5)
    P["pr_tabX"] = probs(4)
    P["pr_tabY"] = probs(4)
    return P


def probe_population() -> Population:
    """The probe panel written as synthetic strategies, in PROBES order."""
    P = _empty(6)
    P["family"][:] = torch.tensor([0, 0, 0, 0, 1, 4])
    P["mem_n"][:4] = torch.tensor([0, 0, 1, 0])
    P["mem_tab"][0, 0] = 0.0  # Cooperator
    P["mem_tab"][1, 0] = 1.0  # Defector
    P["mem_tab"][3, 0] = 0.5  # Random
    P["mem_tab"][2, :4] = torch.tensor([0.0, 1.0, 0.0, 1.0])  # Tit For Tat: joint = 2 * own + opponent
    P["mem_open"][2] = 0.0
    P["fsm_out"][4, :2] = torch.tensor([0.0, 1.0])  # Grudger
    P["fsm_trans"][4, 0] = torch.tensor([0, 1, 0, 1])
    P["fsm_trans"][4, 1] = 1
    P["cy_pat"][5, :2] = torch.tensor([0.0, 1.0])  # Alternator
    P["cy_L"][5] = 2
    return P


class SyntheticPlayer:
    """Rows of a synthetic population as one batched player."""

    def __init__(self, population: Population, rows: Tensor | list[int]):
        self.population = population
        self.rows = torch.as_tensor(rows, dtype=torch.long)

    def reset(self, n: int, device: torch.device | str) -> None:
        assert n == len(self.rows)
        self.p = {k: v[self.rows].to(device) for k, v in self.population.items()}
        self.device, self.n = device, n
        self.fsm_state = torch.zeros(n, dtype=torch.long, device=device)
        self.cum_me = torch.zeros(n, TURNS + 1, device=device)
        self.cum_op = torch.zeros(n, TURNS + 1, device=device)
        self.latched = torch.zeros(n, dtype=torch.bool, device=device)
        self.grudge_count = torch.zeros(n, dtype=torch.long, device=device)
        self.calm_count = torch.zeros(n, dtype=torch.long, device=device)
        self.joint = torch.zeros(n, 3, dtype=torch.long, device=device)  # last three joint moves, newest first
        self.ar = torch.arange(n, device=device)

    def p_defect(self, t: int, me: Tensor, op: Tensor) -> Tensor:
        p, ar = self.p, self.ar
        fam = p["family"]
        out = torch.zeros(self.n, device=self.device)
        j1 = self.joint[:, 0]

        def g4(tab):
            return tab.gather(1, j1[:, None])[:, 0]

        # MEM
        code = torch.zeros(self.n, dtype=torch.long, device=self.device)
        for i in range(min(t, 3)):
            code = code + self.joint[:, i] * (4**i) * (p["mem_n"] > i).long()
        v = p["mem_tab"].gather(1, code[:, None])[:, 0]
        v = torch.where(
            p["mem_n"] == 0, p["mem_tab"][:, 0], torch.where(t < p["mem_n"], p["mem_open"][:, min(t, 2)], v)
        )
        out = torch.where(fam == 0, v, out)
        # FSM
        out = torch.where(fam == 1, p["fsm_out"].gather(1, self.fsm_state[:, None])[:, 0], out)
        # RATE
        if t == 0:
            v = p["rate_open"]
        else:
            w = torch.where(p["rate_w"] == 0, torch.full_like(p["rate_w"], t), p["rate_w"].clamp(max=t))
            rate = (self.cum_op[:, t] - self.cum_op[ar, t - w]) / w.float()
            cond = torch.where(
                p["rate_mode"] == 0, rate > p["rate_thr"], (self.cum_op[:, t] - self.cum_me[:, t]) > p["rate_thr"]
            )
            v = torch.where(cond, p["rate_hi"], p["rate_lo"])
        out = torch.where(fam == 2, v, out)
        # GRUDGE
        v = p["gr_open"] if t == 0 else torch.where(self.latched, g4(p["gr_tab2"]), g4(p["gr_tab1"]))
        out = torch.where(fam == 3, v, out)
        # CYCLE
        v = p["cy_pat"].gather(1, (t % p["cy_L"])[:, None])[:, 0]
        if t > 0:
            v = torch.where((p["cy_has"] > 0) & (op[:, t - 1] > 0.5), p["cy_react"], v)
        out = torch.where(fam == 4, v, out)
        # TIME
        v = p["tm_open"] if t == 0 else torch.where(t < p["tm_t0"], g4(p["tm_tabA"]), g4(p["tm_tabB"]))
        out = torch.where(fam == 5, v, out)
        # PROBER
        jj = p["pr_j"]
        v = p["pr_pat"][:, min(t, 4)]
        if t > 0:
            provoked = (self.cum_op[ar, jj.clamp(max=t)] - self.cum_op[:, 1]) > 0
            v = torch.where(t < jj, v, torch.where(provoked, g4(p["pr_tabY"]), g4(p["pr_tabX"])))
        out = torch.where(fam == 6, v, out)
        e = p["eps"]
        return out * (1 - e) + (1 - out) * e

    def observe(self, t: int, a_me: Tensor, a_op: Tensor) -> None:
        p = self.p
        joint = (2 * a_me + a_op).long()
        self.joint = torch.cat([joint[:, None], self.joint[:, :2]], 1)
        self.fsm_state = p["fsm_trans"][self.ar, self.fsm_state, joint]
        self.cum_me[:, t + 1] = self.cum_me[:, t] + a_me
        self.cum_op[:, t + 1] = self.cum_op[:, t] + a_op
        d = a_op > 0.5
        self.grudge_count = self.grudge_count + d.long()
        self.calm_count = torch.where(d, torch.zeros_like(self.calm_count), self.calm_count + 1)
        self.latched = self.latched | (self.grudge_count >= p["gr_k"])
        unlatch = self.latched & (p["gr_f"] > 0) & (self.calm_count >= p["gr_f"])
        self.latched = self.latched & ~unlatch
        self.grudge_count = torch.where(unlatch, torch.zeros_like(self.grudge_count), self.grudge_count)
