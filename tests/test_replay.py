import numpy as np
import pytest

from tad.data import ARCHIVE, label_mask, load_labels
from tad.metrics import event_metrics
from tad.replay import (MODEL_DIR, advance, alert_log, alerts_until, channel_catalog,
                        channel_groups, clip_segments, f_beta, injection_results,
                        labelled_sequences, overall_status, prepare_channel, running_metrics,
                        status_at, view_window, with_injections)


def test_status_at_levels():
    score = np.array([np.nan, 1.0, 8.0, 10.0, 11.0])
    assert [status_at(score, 10.0, i) for i in range(5)] == ["none", "green", "amber", "amber", "red"]


def test_overall_status_is_worst_live_channel():
    loaded = {"a": {"score": np.array([np.nan, 1.0, 1.0, 11.0]), "threshold": 10.0},
              "b": {"score": np.array([np.nan, np.nan, 9.0]), "threshold": 10.0}}
    assert overall_status(loaded, 0) == "none"
    assert overall_status(loaded, 1) == "green"  # b has no score yet
    assert overall_status(loaded, 2) == "amber"
    assert overall_status(loaded, 3) == "red"  # b's cursor clamps to its last step
    assert overall_status({}, 5) == "none"


def test_alerts_until_cuts_runs_at_step():
    alerts = np.array([0, 1, 1, 1, 0, 1, 1], dtype=bool)
    score = np.array([0, 5, 9, 7, 0, 4, 6], dtype=float)
    rows = alerts_until(alerts, score, 2)
    assert rows == [{"start": 1, "end": 2, "ongoing": True, "peak": 9.0}]
    rows = alerts_until(alerts, score, 6)
    assert [(r["start"], r["end"], r["ongoing"]) for r in rows] == [(1, 3, False), (5, 6, True)]
    assert rows[0]["peak"] == 9.0


def test_channel_groups_split_live_and_sort():
    import pandas as pd
    catalog = pd.DataFrame(
        {"spacecraft": ["SMAP", "SMAP", "MSL", "SMAP", "MSL", "SMAP"],
         "model_path": ["p1.joblib", None, None, None, "c1.joblib", None]},
        index=["P-1", "A-10", "M-1", "A-2", "C-1", "B-1"])
    assert channel_groups(catalog) == [
        ("SMAP", ["P-1"], ["A-2", "A-10", "B-1"]),
        ("MSL", ["C-1"], ["M-1"]),
    ]


def test_alert_log_newest_first_with_acks():
    loaded = {
        "A-1": {"alerts": np.array([1, 1, 0, 0, 1, 1], dtype=bool),
                "score": np.array([5, 7, 0, 0, 6, 9], dtype=float)},
        "B-1": {"alerts": np.array([0, 0, 1, 0], dtype=bool),
                "score": np.array([0, 0, 4, 0], dtype=float)},
    }
    rows = alert_log(loaded, 4, acked=["A-1:0"])
    assert [(r["key"], r["end"], r["ongoing"], r["acked"]) for r in rows] == [
        ("A-1:4", 4, True, False), ("B-1:2", 2, False, False), ("A-1:0", 1, False, True)]
    assert rows[-1]["peak"] == 7.0

    rows = alert_log(loaded, 99)  # past B-1's end: clamped, B-1's run is closed
    assert [(r["key"], r["end"], r["ongoing"]) for r in rows] == [
        ("A-1:4", 5, True), ("B-1:2", 2, False), ("A-1:0", 1, False)]
    assert [(r["key"], r["ongoing"]) for r in alert_log(loaded, 0)] == [("A-1:0", True)]
    assert not any(r["injected"] for r in rows)  # no "injected" key: nothing injected


def test_alert_log_tags_runs_overlapping_an_injection():
    alerts = np.array([1, 1, 0, 0, 0, 1, 1, 0, 1, 0], dtype=bool)
    loaded = {"A-1": {"alerts": alerts, "score": alerts.astype(float), "injected": [(6, 8)]}}
    tags = lambda c: [(r["start"], r["injected"]) for r in alert_log(loaded, c)]
    assert tags(9) == [(8, True), (5, True), (0, False)]
    assert tags(5) == [(5, False), (0, False)]  # cut at the cursor, the run hasn't reached it yet


def test_advance_tick_moves_by_speed_and_stops_at_end():
    state = {"cursor": 0, "playing": True, "speed": 5}
    state = advance(state, "tick", n=12)
    assert state == {"cursor": 5, "playing": True, "speed": 5}
    state = advance(advance(state, "tick", n=12), "tick", n=12)
    assert state == {"cursor": 11, "playing": False, "speed": 5}


def test_advance_tick_ignored_when_paused():
    state = {"cursor": 3, "playing": False, "speed": 5}
    assert advance(state, "tick", n=12) == state


def test_advance_toggle_restarts_at_end():
    state = advance({"cursor": 4, "playing": False, "speed": 1}, "toggle", n=12)
    assert state == {"cursor": 4, "playing": True, "speed": 1}
    assert advance(state, "toggle", n=12)["playing"] is False
    state = advance({"cursor": 11, "playing": False, "speed": 1}, "toggle", n=12)
    assert state == {"cursor": 0, "playing": True, "speed": 1}


def test_advance_seek_and_speed():
    state = {"cursor": 4, "playing": True, "speed": 1}
    assert advance(state, "seek", n=12, value=8)["cursor"] == 8
    assert advance(state, "seek", n=12, value=99)["cursor"] == 11
    assert advance(state, "seek", n=12, value=-3)["cursor"] == 0
    assert advance(state, "speed", n=12, value=20) == {"cursor": 4, "playing": True, "speed": 20}


def test_view_window_fills_then_scrolls():
    assert view_window(0, view=10) == (0, 9)
    assert view_window(9, view=10) == (0, 9)
    assert view_window(25, view=10) == (16, 25)


def test_clip_segments():
    segs = [(0, 3), (5, 8), (12, 20), (30, 31)]
    assert clip_segments(segs, 2, 15) == [(2, 3), (5, 8), (12, 15)]
    assert clip_segments(segs, 9, 11) == []


def test_f_beta():
    assert np.isclose(f_beta(1.0, 1.0), 1.0)
    assert np.isclose(f_beta(1.0, 0.5), 1.25 * 0.5 / (0.25 + 0.5))
    assert f_beta(0.0, 0.0) == 0.0
    assert np.isnan(f_beta(np.nan, 1.0))


def test_running_metrics_only_counts_started_events():
    n = 30
    sequences, classes = [(5, 9), (20, 24)], ["point", "contextual"]
    y = label_mask(n, sequences)
    alerts = np.zeros(n, dtype=bool)
    alerts[1] = True      # false positive before any event
    alerts[7:9] = True    # hits event 1, latency 2

    m = running_metrics(alerts, sequences, classes, y, 3)
    assert (m["tp"], m["fp"], m["fn"]) == (0, 1, 0)
    assert m["precision"] == 0.0 and np.isnan(m["recall"])

    m = running_metrics(alerts, sequences, classes, y, 6)
    assert (m["tp"], m["fp"], m["fn"]) == (0, 1, 1)  # event 1 started, not yet hit

    m = running_metrics(alerts, sequences, classes, y, 15)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0)  # event 2 not started yet
    assert m["mean_latency"] == 2.0

    m = running_metrics(alerts, sequences, classes, y, n - 1)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert np.isclose(m["f05"], f_beta(0.5, 0.5))


def test_running_metrics_empty_start():
    y = np.zeros(10, dtype=bool)
    m = running_metrics(np.zeros(10, dtype=bool), [(5, 8)], ["point"], y, 2)
    assert (m["tp"], m["fp"], m["fn"]) == (0, 0, 0)
    assert np.isnan(m["precision"]) and np.isnan(m["recall"]) and np.isnan(m["f05"])


P1_MODEL = MODEL_DIR / "P-1_summary_kmeans.joblib"
needs_p1 = pytest.mark.skipif(not (ARCHIVE.exists() and P1_MODEL.exists()),
                              reason="needs archive/ and P-1 model")


@needs_p1
def test_p1_scores_match_saved_metrics():
    labels = load_labels()
    catalog = channel_catalog(labels)
    assert catalog.loc["P-1", "model_path"] == P1_MODEL
    assert catalog.model_path.isna().sum() == len(catalog) - 1

    d = prepare_channel("P-1", labels, P1_MODEL)
    saved = d["bundle"]["metrics"]
    events, m = event_metrics(d["alerts"], d["sequences"], d["classes"], d["y"])
    assert (m["tp"], m["fp"], m["fn"]) == (saved["tp"], saved["fp"], saved["fn"])
    assert events.latency.mean() == saved["mean_latency"]


@needs_p1
def test_p1_running_metrics_at_end_match_saved():
    d = prepare_channel("P-1", load_labels(), P1_MODEL)
    saved = d["bundle"]["metrics"]
    m = running_metrics(d["alerts"], d["sequences"], d["classes"], d["y"], len(d["signal"]) - 1)
    assert (m["tp"], m["fp"], m["fn"]) == (saved["tp"], saved["fp"], saved["fn"])
    assert m["mean_latency"] == saved["mean_latency"]


def test_injection_results_move_through_statuses():
    alerts = np.zeros(40, dtype=bool)
    alerts[12:15] = True
    data = {"alerts": alerts}
    caught = {"id": 1, "kind": "flatline", "start": 10, "duration": 5}
    missed = {"id": 2, "kind": "spike", "start": 30, "duration": 3}
    status = lambda c: [(r["status"], r["latency"]) for r in injection_results(data, [caught, missed], c)]
    assert status(5) == [("pending", None), ("pending", None)]
    assert status(11) == [("watching", None), ("pending", None)]
    assert status(12) == [("detected", 2), ("pending", None)]
    assert status(31) == [("detected", 2), ("watching", None)]
    assert status(32) == [("detected", 2), ("missed", None)]
    rows = injection_results(data, [caught], 39)
    assert (rows[0]["id"], rows[0]["kind"], rows[0]["start"], rows[0]["end"]) == (1, "flatline", 10, 14)


def test_injection_results_clamp_cursor_and_skip_injections_past_end():
    data = {"alerts": np.zeros(10, dtype=bool)}
    late = {"id": 1, "kind": "spike", "start": 10, "duration": 3}
    tail = {"id": 2, "kind": "spike", "start": 8, "duration": 5}
    assert [r["id"] for r in injection_results(data, [late, tail], 99)] == [2]
    assert injection_results(data, [tail], 99)[0]["status"] == "missed"


@needs_p1
def test_with_no_injections_returns_base_data():
    d = prepare_channel("P-1", load_labels(), P1_MODEL)
    assert with_injections(d, []) is d


@needs_p1
def test_p1_injected_flatline_is_detected_and_counted():
    d = prepare_channel("P-1", load_labels(), P1_MODEL)
    flat = {"id": 1, "kind": "flatline", "start": 6000, "duration": 150, "magnitude": None}
    j = with_injections(d, [flat])
    n = len(d["signal"])

    assert np.array_equal(j["score"][:6000], d["score"][:6000], equal_nan=True)  # causal
    assert not np.array_equal(j["signal"], d["signal"])
    assert j["injected"] == [(6000, 6149)]
    assert j["sequences"][-1] == (6000, 6149) and j["classes"][-1] == "injected"
    assert j["y"][6000:6150].all() and not d["y"][6000:6150].any()
    assert labelled_sequences(j) == labelled_sequences(d) == list(d["sequences"])

    [r] = injection_results(j, [flat], n - 1)
    assert r["status"] == "detected" and r["latency"] > 0
    m = running_metrics(j["alerts"], j["sequences"], j["classes"], j["y"], n - 1)
    assert (m["tp"], m["fp"], m["fn"]) == (4, 0, 0)
