import numpy as np
import pytest

pytest.importorskip("pyspiel")

from playread.games.leduc import LeducTree, check_valid, normalise  # noqa: E402
from playread.strategies.leduc import mlp_tables  # noqa: E402


@pytest.fixture(scope="module")
def tree():
    return LeducTree()


def test_tree_size(tree):
    assert tree.S == 936 and tree.A == 3
    assert len(tree.term_weight) == 5520


def test_tables_are_valid(tree):
    uniform = normalise(np.ones((tree.S, tree.A)), tree.mask)
    assert check_valid(tree, uniform[None])["ok"]
    assert check_valid(tree, mlp_tables(tree, [0, 1]))["ok"]


def test_margins_are_antisymmetric(tree):
    tables = mlp_tables(tree, [0, 1, 2])
    M = tree.margins(tables, tables)
    np.testing.assert_allclose(M, -M.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(M), 0.0, atol=1e-12)


def test_sequence_form_matches_openspiel(tree):
    assert tree.verify_sequence_form(mlp_tables(tree, [0, 1]), n_pairs=2) < 1e-9
