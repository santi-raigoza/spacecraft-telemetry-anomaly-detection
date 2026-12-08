import numpy as np
import pytest

from tad.features import FEATURE_SETS, SUMMARY_COLUMNS, Standardizer, flat_run_length, summary
from tad.windows import make_windows

X = np.array([0.1, 0.2, 0.2, 0.2, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.3])


def test_flat_run_length():
    np.testing.assert_array_equal(flat_run_length(X), [1, 1, 2, 3, 1, 2, 1, 2, 3, 4, 1])


def test_flat_run_length_eps():
    x = np.array([0.0, 0.01, 0.02, 1.0])
    np.testing.assert_array_equal(flat_run_length(x, eps=0.015), [1, 2, 3, 1])


def test_summary_columns_on_hand_made_series():
    w = 5
    S = summary(X, w)
    assert S.shape == (len(X) - w + 1, len(SUMMARY_COLUMNS))
    col = {c: S[:, i] for i, c in enumerate(SUMMARY_COLUMNS)}
    # [0.1, 0.2, 0.2, 0.2, 0.5]
    assert col["longest_flat"][0] == 3
    assert col["current_flat"][0] == 1
    assert np.isclose(col["zero_diff_frac"][0], 2 / 4)
    # [0.5, 0.1, 0.1, 0.1, 0.1]
    assert col["longest_flat"][5] == 4
    assert col["current_flat"][5] == 4
    # [0.2, 0.2, 0.5, 0.5, 0.1]: 0.2 run cut at window start
    assert col["longest_flat"][2] == 2


def test_current_flat_counts_beyond_the_window():
    x = np.r_[np.zeros(10), 1.0]
    S = summary(x, 4)
    current = S[:, SUMMARY_COLUMNS.index("current_flat")]
    longest = S[:, SUMMARY_COLUMNS.index("longest_flat")]
    assert current[6] == 10   # 10 zeros so far
    assert longest[6] == 4    # capped at w


@pytest.mark.parametrize("name", list(FEATURE_SETS))
def test_feature_sets_align_with_windows(name):
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(size=200), 1)
    w = 16
    F = FEATURE_SETS[name](x, w)
    assert F.shape[0] == make_windows(x, w).shape[0]
    assert F.dtype == np.float32


@pytest.mark.parametrize("name", list(FEATURE_SETS))
def test_feature_sets_are_causal(name):
    rng = np.random.default_rng(1)
    x = np.round(rng.normal(size=200), 1)
    w, t = 16, 120
    future = x.copy()
    future[t + 1:] = rng.normal(size=len(x) - t - 1)
    a, b = FEATURE_SETS[name](x, w), FEATURE_SETS[name](future, w)
    last_row = t - w + 1  # last window ending by step t
    np.testing.assert_array_equal(a[: last_row + 1], b[: last_row + 1])


def test_standardizer_handles_constant_columns():
    A = np.array([[1.0, 5.0], [3.0, 5.0]])
    Z = Standardizer().fit(A).transform(A)
    np.testing.assert_allclose(Z[:, 0], [-1, 1])
    np.testing.assert_allclose(Z[:, 1], [0, 0])
