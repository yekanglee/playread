import pytest
import torch

from playread.games.hill import CONDITIONS, HELDOUT_CONDITIONS, STANDARD_CONDITION, TRAIN_CONDITIONS, Hill, make_env
from playread.strategies.hill import ScriptedPolicy

MIRROR = torch.tensor([-1.0, 1.0])


class LinearPolicy:
    """Deterministic: a pull toward the hill, a push toward the opponent and a constant force."""

    def __init__(self, bias, pull=1.5, push=0.8):
        self.bias, self.pull, self.push = torch.tensor(bias), pull, push

    def reset(self, batch_size, device):
        pass

    def __call__(self, s, seat):
        return self.pull * s[:, 8:10] + self.push * (s[:, 4:6] - s[:, 0:2]) + self.bias

    def observe(self, *args):
        pass


def starts(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = (torch.rand(n, 2, generator=g) - 0.5) * 1.6
    return a, -a + 0.05 * torch.randn(n, 2, generator=g)


def test_conditions():
    assert len(CONDITIONS) == 9
    assert CONDITIONS[STANDARD_CONDITION] == (0.25, 0.0)
    assert HELDOUT_CONDITIONS == (8, 0, 6)
    assert sorted(TRAIN_CONDITIONS + HELDOUT_CONDITIONS) == list(range(9))


def test_wind_flip_mirror_symmetry():
    """Mirroring x (starts, wind and the constant forces) leaves every margin unchanged."""
    pa, pb = starts(64)
    a, b = LinearPolicy([0.3, -0.2]), LinearPolicy([-0.1, 0.4], pull=0.5)
    am, bm = LinearPolicy([-0.3, -0.2]), LinearPolicy([0.1, 0.4], pull=0.5)
    for damping, wind in [(0.40, 0.10), (0.15, -0.10)]:
        m = Hill(damping, wind).match(a, b, 64, init=(pa.clone(), pb.clone()))
        mm = Hill(damping, -wind).match(am, bm, 64, init=(pa * MIRROR, pb * MIRROR))
        torch.testing.assert_close(m, mm, atol=1e-6, rtol=0)
        # the wind matters, so the check is not vacuous
        assert (Hill(damping, -wind).match(a, b, 64, init=(pa.clone(), pb.clone())) != m).any()


def test_conditions_closed_under_mirroring():
    assert {(damping, -wind) for damping, wind in CONDITIONS} == set(CONDITIONS)


def test_swapping_seats_flips_the_margin():
    pa, pb = starts(64, seed=1)
    a, b = LinearPolicy([0.3, -0.2]), LinearPolicy([-0.1, 0.4], pull=0.5)
    env = make_env(4)
    m1 = env.match(a, b, 64, init=(pa.clone(), pb.clone()))
    m2 = env.match(b, a, 64, init=(pb.clone(), pa.clone()))
    torch.testing.assert_close(m1, -m2, atol=1e-6, rtol=0)


@pytest.mark.parametrize("hard", [True, False])
def test_margin_in_unit_interval(hill_population, hard):
    pop, train, test = hill_population
    rows = train[:48]
    env = make_env(8)
    g = torch.Generator().manual_seed(0)
    a, b = ScriptedPolicy([pop[i]["params"] for i in rows]), ScriptedPolicy([pop[i]["params"] for i in test[:48]])
    m = env.match(a, b, 48, hard=hard, generator=g)
    assert m.shape == (48,)
    assert m.abs().max() <= 1.0
    assert m.std() > 0


def test_record_shapes(hill_record):
    rec = hill_record
    assert rec["state"].shape == (2, 12, 100, 15)
    assert rec["action"].shape == rec["opp_action"].shape == (2, 12, 100, 2)
    assert set(rec["condition"].unique().tolist()) <= set(TRAIN_CONDITIONS)
    # episode e against probe p is played under TRAIN_CONDITIONS[(p + e) % 6]
    for r in range(12):
        p, e = divmod(r, 2)
        assert (rec["condition"][:, r] == TRAIN_CONDITIONS[(p + e) % 6]).all()
