import numpy as np
import torch

from playread.data.hill import population, sample_record
from playread.strategies.hill import PROBE_NAMES


def fake_records(n=5, per_probe=3, T=4):
    R = len(PROBE_NAMES) * per_probe
    ids = torch.arange(n * R, dtype=torch.float32).view(n, R, 1, 1)
    state = ids.expand(n, R, T, 15).clone()
    return {"state": state, "action": torch.zeros(n, R, T, 2), "opp_action": torch.zeros(n, R, T, 2)}, R


def episodes(sub, R):
    """Recorded episode index of every chosen slot, read back from the state values."""
    n = sub["state"].shape[0]
    return (sub["state"][:, :, 0, 0] - torch.arange(n)[:, None] * R).long()


def test_same_seed_same_subset():
    rec, R = fake_records()
    a, b = sample_record(rec, [0, 2, 4], 3, seed=8), sample_record(rec, [0, 2, 4], 3, seed=8)
    for key in a:
        assert torch.equal(a[key], b[key])
    assert not torch.equal(episodes(a, R), episodes(sample_record(rec, [0, 2, 4], 3, seed=9), R))


def test_subset_draws_distinct_probes():
    rec, R = fake_records()
    cols = episodes(sample_record(rec, range(5), 4, seed=0), R)
    assert cols.shape == (5, 4)
    for row in cols:
        probes = (row // 3).tolist()
        assert len(set(probes)) == 4


def test_full_budget_returns_the_whole_record():
    rec, R = fake_records()
    cols = episodes(sample_record(rec, range(5), R, seed=0), R)
    assert torch.equal(cols, torch.arange(R).repeat(5, 1))


def test_population_split_is_deterministic():
    pop_a, train_a, test_a = population(seed=0)
    pop_b, train_b, test_b = population(seed=0)
    assert (len(pop_a), len(train_a), len(test_a)) == (700, 500, 200)
    assert train_a == train_b and test_a == test_b
    assert not set(train_a) & set(test_a)
    assert all(np.allclose(list(p["params"].values()), list(q["params"].values())) for p, q in zip(pop_a, pop_b))
    assert population(seed=1)[2] != test_a
