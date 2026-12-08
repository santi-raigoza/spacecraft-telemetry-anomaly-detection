"""Sliding windows and score alignment."""
import numpy as np


def make_windows(x, w):
    """Row i is x[i : i + w], scored at step i + w - 1."""
    return np.lib.stride_tricks.sliding_window_view(x, w).astype(np.float32)


def full_length(window_scores, n, w):
    """Window scores at each window's last step; first w - 1 steps NaN."""
    s = np.full(n, np.nan)
    s[w - 1:] = window_scores
    return s
