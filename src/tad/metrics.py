"""Evaluation metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def alert_segments(alerts):
    """Inclusive (start, end) of each alert run."""
    d = np.diff(np.r_[0, alerts.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def event_metrics(alerts, sequences, classes, y):
    """Per-event table and event precision/recall/F1. An alert run touching no label is one FP."""
    rows = []
    for (s, e), cls in zip(sequences, classes):
        hits = np.flatnonzero(alerts[s:e + 1])
        rows.append({"start": s, "end": e, "class": cls,
                     "detected": len(hits) > 0, "latency": hits[0] if len(hits) else np.nan})
    events = pd.DataFrame(rows)
    tp = int(events.detected.sum())
    fp = sum(not y[s:e + 1].any() for s, e in alert_segments(alerts))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(events)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return events, {"event_precision": precision, "event_recall": recall, "event_f1": f1,
                    "tp": tp, "fp": fp, "fn": len(events) - tp}


def auc_in_out(score, y):
    """(ROC-AUC, median score in anomalies / outside), ignoring NaN steps."""
    scored = ~np.isnan(score)
    auc = roc_auc_score(y[scored], score[scored])
    in_out = np.nanmedian(score[y]) / np.nanmedian(score[~y])
    return auc, in_out
