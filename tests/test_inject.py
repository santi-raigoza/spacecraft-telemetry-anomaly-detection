import numpy as np
import pytest

from tad.inject import KINDS, apply_injections, injection_segments


@pytest.fixture
def signal():
    return np.sin(np.arange(100) / 5.0)


def inj(kind, start=20, duration=10, magnitude=2.0, seed=0):
    return {"id": 1, "kind": kind, "start": start, "duration": duration,
            "magnitude": magnitude, "seed": seed}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_each_kind_changes_only_its_range(signal, kind):
    out = apply_injections(signal, [inj(kind)])
    changed = np.flatnonzero(out != signal)
    assert changed.size > 0
    assert changed.min() >= 20 and changed.max() <= 29


def test_spike_and_level_shift_add_magnitude_sigma(signal):
    sigma = signal.std()
    for kind in ["spike", "level_shift"]:
        out = apply_injections(signal, [inj(kind)])
        assert np.allclose(out[20:30] - signal[20:30], 2.0 * sigma)


def test_flatline_holds_start_value(signal):
    out = apply_injections(signal, [inj("flatline", magnitude=None)])
    assert np.all(out[20:30] == signal[20])
    assert out[30] == signal[30]


def test_drift_ramps_up_to_magnitude_sigma(signal):
    out = apply_injections(signal, [inj("drift")])
    added = out[20:30] - signal[20:30]
    assert np.all(np.diff(added) > 0)
    assert np.isclose(added[-1], 2.0 * signal.std())


def test_noise_is_seeded(signal):
    a = apply_injections(signal, [inj("noise", seed=7)])
    b = apply_injections(signal, [inj("noise", seed=7)])
    c = apply_injections(signal, [inj("noise", seed=8)])
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_ranges_clip_at_end(signal):
    out = apply_injections(signal, [inj("level_shift", start=95, duration=10)])
    assert np.flatnonzero(out != signal).tolist() == [95, 96, 97, 98, 99]
    assert injection_segments([inj("spike", start=95, duration=10)], 100) == [(95, 99)]


def test_injection_past_end_is_ignored(signal):
    late = inj("spike", start=100)
    assert np.array_equal(apply_injections(signal, [late]), signal)
    assert injection_segments([late], 100) == []


def test_input_is_not_modified(signal):
    before = signal.copy()
    apply_injections(signal, [inj(k) for k in KINDS])
    assert np.array_equal(signal, before)


def test_sigma_comes_from_the_original_signal(signal):
    shift = inj("level_shift", start=0, duration=100, magnitude=10.0)
    spike = inj("spike", start=50, duration=1)
    out = apply_injections(signal, [shift, spike])
    assert np.isclose(out[50] - signal[50], 12.0 * signal.std())


def test_no_injections_returns_equal_copy(signal):
    out = apply_injections(signal, [])
    assert np.array_equal(out, signal) and out is not signal


@pytest.mark.parametrize("bad", [{"kind": "wobble"}, {"duration": 0}, {"start": -1}])
def test_invalid_injection_raises(signal, bad):
    with pytest.raises(ValueError):
        apply_injections(signal, [{**inj("spike"), **bad}])
