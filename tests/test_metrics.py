import numpy as np
from scipy.stats import spearmanr

from playread.evaluation.metrics import bootstrap_ci, mae, sign_accuracy, spearman


def test_spearman_known_values():
    true = np.array([[0.1, 0.4, -0.3, 0.9, 0.0], [0.1, 0.4, -0.3, 0.9, 0.0]])
    pred = np.array([[1.0, 2.0, 0.0, 3.0, 0.5], [-1.0, -2.0, 0.0, -3.0, -0.5]])
    np.testing.assert_allclose(spearman(pred, true), [1.0, -1.0])
    # one swapped pair among five: 1 - 6 * 2 / (5 * 24)
    swapped = np.array([[0.0, 2.0, -1.0, 3.0, 1.0]])
    np.testing.assert_allclose(spearman(swapped, true[:1]), [1 - 12 / 120])


def test_spearman_matches_scipy_without_ties():
    rng = np.random.default_rng(0)
    pred, true = rng.normal(size=(20, 100)), rng.normal(size=(20, 100))
    ref = [spearmanr(p, t)[0] for p, t in zip(pred, true)]
    np.testing.assert_allclose(spearman(pred, true), ref, atol=1e-12)


def test_spearman_undefined_rows():
    pred = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], [1.0, 2.0, np.nan, 4.0]])
    true = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    out = spearman(pred, true)
    assert out[0] == 1.0 and np.isnan(out[1]) and np.isnan(out[2])


def test_mae_and_sign_accuracy():
    pred = np.array([[0.5, -0.5, 0.01, 0.2]])
    true = np.array([[0.4, 0.3, -0.01, 0.2]])
    np.testing.assert_allclose(mae(pred, true), [(0.1 + 0.8 + 0.02 + 0.0) / 4])
    # |true| <= 0.02 is ignored: 2 of the 3 decided signs are right
    np.testing.assert_allclose(sign_accuracy(pred, true), [2 / 3])


def test_bootstrap_ci_brackets_the_mean():
    x = np.random.default_rng(0).normal(0.5, 0.1, size=200)
    mean, (lo, hi) = bootstrap_ci(x)
    assert lo < mean < hi
    assert bootstrap_ci(x) == bootstrap_ci(x)
