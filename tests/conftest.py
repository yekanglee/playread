import pytest
import torch

from playread.data.hill import population, record_probes_cross

torch.set_num_threads(min(4, torch.get_num_threads()))  # small tensors; more threads only add overhead


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def hill_population():
    return population(seed=0)


@pytest.fixture(scope="session")
def hill_record(hill_population):
    """Two held-out strategies, two episodes against each of the six probes, spread over conditions."""
    pop, _, test = hill_population
    return record_probes_cross(pop, test[:2], episodes_per_probe=2, seed=0)
