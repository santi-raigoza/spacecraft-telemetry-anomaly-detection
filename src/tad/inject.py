"""Synthetic anomalies for a test signal. Magnitude is in multiples of the clean signal's std."""
import numpy as np

# Form defaults; magnitude None = unused.
KINDS = {
    "spike": {"duration": 3, "magnitude": 4.0},
    "flatline": {"duration": 150, "magnitude": None},  # holds the start value
    "drift": {"duration": 200, "magnitude": 3.0},
    "level_shift": {"duration": 150, "magnitude": 2.0},
    "noise": {"duration": 150, "magnitude": 1.0},  # std = magnitude
}


def _check(injection):
    if injection["kind"] not in KINDS:
        raise ValueError(f"unknown injection kind {injection['kind']!r}")
    if injection["start"] < 0:
        raise ValueError("injection start must be >= 0")
    if injection["duration"] < 1:
        raise ValueError("injection duration must be >= 1")


def injection_segments(injections, n):
    """Inclusive (start, end) of each injection, clipped to n steps."""
    return [(inj["start"], min(inj["start"] + inj["duration"], n) - 1)
            for inj in injections if inj["start"] < n]


def apply_injections(signal, injections):
    """A copy of `signal` with the injections applied in order."""
    x = np.array(signal, dtype=float)
    sigma = float(np.std(x))
    for inj in injections:
        _check(inj)
        s, d = inj["start"], inj["duration"]
        if s >= len(x):
            continue
        part = slice(s, min(s + d, len(x)))
        k = part.stop - s
        size = (inj.get("magnitude") or 0.0) * sigma
        kind = inj["kind"]
        if kind == "spike" or kind == "level_shift":
            x[part] += size
        elif kind == "flatline":
            x[part] = x[s]
        elif kind == "drift":
            x[part] += size * np.arange(1, d + 1)[:k] / d
        elif kind == "noise":
            x[part] += np.random.default_rng(inj.get("seed", 0)).normal(0.0, size, d)[:k]
    return x
