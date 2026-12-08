"""Window feature sets. Row i describes x[i : i + w] and uses no later data."""
import numpy as np

from tad.windows import make_windows

SUMMARY_COLUMNS = ["std", "mean_abs_diff", "zero_diff_frac", "longest_flat", "current_flat"]


def raw(x, w):
    """Raw window values."""
    return make_windows(x, w)


def diffs(x, w):
    """First differences in each window."""
    return make_windows(np.diff(x), w - 1)


def flat_run_length(x, eps=0.0):
    """Length of the flat run ending at each step (flat: |diff| <= eps)."""
    x = np.asarray(x, dtype=float)
    new_run = np.r_[True, np.abs(np.diff(x)) > eps]
    starts = np.flatnonzero(new_run)
    run_start = starts[np.cumsum(new_run) - 1]
    return np.arange(len(x)) - run_start + 1


def summary(x, w, eps=0.0):
    """Movement statistics per window, columns as in SUMMARY_COLUMNS."""
    x = np.asarray(x, dtype=float)
    win = make_windows(x, w).astype(float)
    d = np.abs(make_windows(np.diff(x), w - 1).astype(float))
    cf = flat_run_length(x, eps)
    # runs are cut off at the window start
    longest = np.minimum(make_windows(cf, w), np.arange(1, w + 1)).max(axis=1)
    return np.column_stack([
        win.std(axis=1),
        d.mean(axis=1),
        (d <= eps).mean(axis=1),
        longest,
        cf[w - 1:],
    ]).astype(np.float32)


def raw_summary(x, w):
    """Raw values plus summary columns."""
    return np.hstack([raw(x, w), summary(x, w)])


FEATURE_SETS = {"raw": raw, "diffs": diffs, "summary": summary, "raw+summary": raw_summary}


class Standardizer:
    """Per-column z-scoring; constant columns get scale 1."""

    def fit(self, X):
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)
