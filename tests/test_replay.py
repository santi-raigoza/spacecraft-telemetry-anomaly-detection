import pytest

from tad.data import ARCHIVE, load_labels
from tad.metrics import event_metrics
from tad.replay import MODEL_DIR, channel_catalog, prepare_channel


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
