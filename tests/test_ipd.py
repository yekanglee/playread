import torch

from playread.games.ipd import PAYOFF, TURNS, mean_scores, payoff_rows, play
from playread.strategies.ipd import PROBES, SyntheticPlayer, probe_population, sample_population

NAMES = ("Cooperator", "Defector", "Tit For Tat", "Grudger", "Alternator")
COOPERATOR, DEFECTOR, TFT, GRUDGER, ALTERNATOR = (PROBES.index(n) for n in NAMES)


def match(i, j, population=None, turns=TURNS):
    P = probe_population() if population is None else population
    return play(SyntheticPlayer(P, [i]), SyntheticPlayer(P, [j]), 1, turns=turns)


def test_payoffs():
    assert PAYOFF.tolist() == [[3.0, 0.0], [5.0, 1.0]]
    a, b = torch.tensor([[0, 0, 1, 1]]), torch.tensor([[0, 1, 0, 1]])
    pa, pb = payoff_rows(a, b)
    assert pa.tolist() == [[3.0, 0.0, 5.0, 1.0]] and pb.tolist() == [[3.0, 5.0, 0.0, 1.0]]
    sa, sb = mean_scores(a, b)
    assert sa.item() == 9 / 4 and sb.item() == 9 / 4


def test_probe_strategies():
    a, b = match(COOPERATOR, DEFECTOR)
    assert a.sum() == 0 and b.sum() == TURNS
    assert [s.item() for s in mean_scores(a, b)] == [0.0, 5.0]
    a, b = match(TFT, DEFECTOR)
    assert a[0, 0] == 0 and a[0, 1:].sum() == TURNS - 1
    a, b = match(TFT, ALTERNATOR, turns=10)
    assert b[0].tolist() == [0, 1] * 5
    assert torch.equal(a[0, 1:], b[0, :-1])  # tit for tat copies the last move
    a, b = match(GRUDGER, ALTERNATOR, turns=10)
    assert a[0].tolist() == [0, 0] + [1] * 8  # defects forever after the first defection


def test_synthetic_population():
    P = sample_population(64, seed=3)
    Q = sample_population(64, seed=3)
    assert all(torch.equal(P[k], Q[k]) for k in P)
    assert not torch.equal(sample_population(64, seed=4)["family"], P["family"])
    player, opponent = SyntheticPlayer(P, range(64)), SyntheticPlayer(probe_population(), [3] * 64)  # Random
    me, op = torch.zeros(64, TURNS), torch.zeros(64, TURNS)
    player.reset(64, "cpu")
    opponent.reset(64, "cpu")
    g = torch.Generator().manual_seed(0)
    for t in range(40):
        q = player.p_defect(t, me, op)
        assert torch.all((q >= 0) & (q <= 1))
        a = (torch.rand(64, generator=g) < q).float()
        b = (torch.rand(64, generator=g) < opponent.p_defect(t, op, me)).float()
        me[:, t], op[:, t] = a, b
        player.observe(t, a, b)
        opponent.observe(t, b, a)
