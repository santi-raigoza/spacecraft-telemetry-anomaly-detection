"""Fit, threshold, alert and score one detector."""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from tad.metrics import event_metrics
from tad.windows import full_length


def evaluate(det, X_fit, X_val, X_test, n_test, sequences, classes, y_test, w, q=99):
    """Fit, threshold at the q-th validation percentile, and evaluate on test."""
    det.fit(X_fit, X_val)
    threshold = np.percentile(det.score(X_val), q)
    score = full_length(det.score(X_test), n_test, w)
    alerts = score > threshold  # NaN never alerts
    events, metrics = event_metrics(alerts, sequences, classes, y_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, alerts, average="binary", zero_division=0)
    metrics.update(point_precision=p, point_recall=r, point_f1=f,
                   mean_latency=events.latency.mean(), threshold=threshold)
    return {"det": det, "threshold": threshold, "score": score, "alerts": alerts,
            "events": events, "metrics": metrics}
