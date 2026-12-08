import numpy as np
import pytest

from tad.data import ARCHIVE, load_labels
from tad.metrics import event_metrics
from tad.replay import MODEL_DIR, alerts_until, channel_catalog, prepare_channel, status_at


def test_status_at_levels():
    score = np.array([np.nan, 1.0, 8.0, 10.0, 11.0])
    assert [status_at(score, 10.0, i) for i in range(5)] == ["none", "green", "amber", "amber", "red"]


def test_alerts_until_cuts_runs_at_step():
    alerts = np.array([0, 1, 1, 1, 0, 1, 1], dtype=bool)
    score = np.array([0, 5, 9, 7, 0, 4, 6], dtype=float)
    rows = alerts_until(alerts, score, 2)
    assert rows == [{"start": 1, "end": 2, "ongoing": True, "peak": 9.0}]
    rows = alerts_until(alerts, score, 6)
    assert [(r["start"], r["end"], r["ongoing"]) for r in rows] == [(1, 3, False), (5, 6, True)]
    assert rows[0]["peak"] == 9.0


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
