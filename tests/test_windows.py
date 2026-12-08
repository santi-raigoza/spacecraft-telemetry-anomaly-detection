import numpy as np

from tad.windows import full_length, make_windows


def test_make_windows_shape_and_alignment():
    x = np.arange(10, dtype=float)
    X = make_windows(x, 4)
    assert X.shape == (7, 4)
    # row i ends at step i + w - 1
    assert all(X[i, -1] == i + 3 for i in range(len(X)))


def test_full_length_places_scores_at_window_end():
    s = full_length(np.array([1.0, 2.0, 3.0]), n=5, w=3)
    assert np.isnan(s[:2]).all()
    np.testing.assert_array_equal(s[2:], [1.0, 2.0, 3.0])
