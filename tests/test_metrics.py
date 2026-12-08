import numpy as np

from tad.data import label_mask
from tad.metrics import alert_segments, event_metrics


def test_alert_segments():
    alerts = np.array([0, 1, 1, 0, 0, 1, 0, 1], dtype=bool)
    assert alert_segments(alerts) == [(1, 2), (5, 5), (7, 7)]


def test_event_metrics_counts_tp_fp_fn():
    n = 30
    sequences = [(5, 9), (15, 19), (25, 27)]
    classes = ["point", "contextual", "point"]
    y = label_mask(n, sequences)
    alerts = np.zeros(n, dtype=bool)
    alerts[7:12] = True   # hits event 1, latency 2
    alerts[0:2] = True    # false positive
    alerts[22] = True     # false positive
    events, m = event_metrics(alerts, sequences, classes, y)
    assert events.detected.tolist() == [True, False, False]
    assert events.latency.iloc[0] == 2
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 2)
    assert np.isclose(m["event_precision"], 1 / 3)
    assert np.isclose(m["event_recall"], 1 / 3)
