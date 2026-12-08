"""Data layer for the replay dashboard: saved models, causal scores, and state at a replay step."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tad.data import ARCHIVE, label_mask, load_channel
from tad.features import FEATURE_SETS
from tad.inject import apply_injections, injection_segments
from tad.metrics import alert_segments, event_metrics
from tad.windows import full_length

MODEL_DIR = ARCHIVE.parent / "models"
WARN_FRAC = 0.8  # amber from this fraction of the threshold
VIEW = 500  # steps shown in the scrolling panels


def load_bundle(path):
    """A model bundle saved by notebook 03."""
    return joblib.load(path)


def score_channel(bundle, test):
    """(score, alerts) for every test step; score is NaN for the first window - 1 steps."""
    w = bundle["window"]
    F = bundle["scaler"].transform(FEATURE_SETS[bundle["features"]](test, w))
    score = full_length(bundle["detector"].score(F), len(test), w)
    return score, score > bundle["threshold"]  # NaN never alerts


def channel_catalog(labels, model_dir=MODEL_DIR):
    """One row per labeled channel: spacecraft and its model path (None if no model)."""
    model_dir = Path(model_dir)
    paths = [sorted(model_dir.glob(f"{chan}_*.joblib")) for chan in labels.index]
    return pd.DataFrame({"spacecraft": labels.spacecraft.values,
                         "model_path": [p[0] if p else None for p in paths]},
                        index=labels.index)


def channel_groups(catalog):
    """[(spacecraft, live, no_model)] in catalog order of spacecraft; channel names sorted
    by subsystem letter, then number (A-2 before A-10)."""
    def key(chan):
        letter, _, num = chan.partition("-")
        return letter, int(num) if num.isdigit() else 0

    groups = []
    for craft, rows in catalog.groupby("spacecraft", sort=False):
        live = rows.model_path.notna()
        groups.append((craft, sorted(rows.index[live], key=key), sorted(rows.index[~live], key=key)))
    return groups


def prepare_channel(chan, labels, model_path, archive=ARCHIVE):
    """Everything the dashboard replays for one channel."""
    bundle = load_bundle(model_path)
    _, test = load_channel(chan, archive)
    score, alerts = score_channel(bundle, test)
    sequences = labels.loc[chan, "sequences"]
    return {"chan": chan, "spacecraft": labels.loc[chan, "spacecraft"], "signal": test,
            "score": score, "alerts": alerts, "threshold": float(bundle["threshold"]),
            "sequences": sequences, "classes": labels.loc[chan, "classes"],
            "y": label_mask(len(test), sequences), "injected": [], "bundle": bundle}


def with_injections(data, injections):
    """`data` with injections applied, rescored, and added to the labels as "injected" events."""
    if not injections:
        return data
    signal = apply_injections(data["signal"], injections)
    score, alerts = score_channel(data["bundle"], signal)
    injected = injection_segments(injections, len(signal))
    sequences = list(data["sequences"]) + injected
    return {**data, "signal": signal, "score": score, "alerts": alerts, "injected": injected,
            "sequences": sequences, "classes": list(data["classes"]) + ["injected"] * len(injected),
            "y": label_mask(len(signal), sequences)}


def labelled_sequences(data):
    """The real labelled events, without injected ones."""
    return [seq for seq, c in zip(data["sequences"], data["classes"]) if c != "injected"]


def injection_results(data, injections, cursor):
    """Each injection's status at the cursor: pending, watching, detected (with latency) or missed."""
    alerts = data["alerts"]
    i = min(cursor, len(alerts) - 1)
    rows = []
    for inj, (s, e) in zip([j for j in injections if j["start"] < len(alerts)],
                           injection_segments(injections, len(alerts))):
        hits = np.flatnonzero(alerts[s:min(e, i) + 1]) if s <= i else []
        if s > i:
            status = "pending"
        elif len(hits):
            status = "detected"
        else:
            status = "missed" if i >= e else "watching"
        rows.append({"id": inj["id"], "kind": inj["kind"], "start": s, "end": e, "status": status,
                     "latency": int(hits[0]) if len(hits) else None})
    return rows


def status_at(score, threshold, i, warn_frac=WARN_FRAC):
    """'none' before the first score, else 'red' above threshold, 'amber' near it, 'green'."""
    s = score[i]
    if np.isnan(s):
        return "none"
    if s > threshold:
        return "red"
    return "amber" if s >= warn_frac * threshold else "green"


STATUS_RANK = ["none", "green", "amber", "red"]  # least to most severe


def channel_status(d, cursor):
    """A prepared channel's status at the cursor, clamped to the channel's length."""
    return status_at(d["score"], d["threshold"], min(cursor, len(d["score"]) - 1))


def overall_status(loaded, cursor):
    """The worst status across loaded channels; 'none' if there are none or none has a score."""
    return max((channel_status(d, cursor) for d in loaded.values()),
               key=STATUS_RANK.index, default="none")


def alerts_until(alerts, score, i):
    """Alert runs within steps 0..i, with peak score; a run still on at step i is ongoing."""
    rows = []
    for s, e in alert_segments(alerts[:i + 1]):
        rows.append({"start": int(s), "end": int(e), "ongoing": bool(e == i),
                     "peak": float(np.nanmax(score[s:e + 1]))})
    return rows


def alert_log(loaded, cursor, acked=()):
    """Alert runs of every loaded channel up to the cursor, newest first.

    `loaded` maps channel -> prepared data; the cursor is clamped to each channel's length.
    Each row gets a stable `key` ("chan:start"), whether it is in `acked`, and whether it
    overlaps one of the channel's `injected` segments so far.
    """
    acked = set(acked)
    rows = []
    for chan, d in loaded.items():
        i = min(cursor, len(d["score"]) - 1)
        for r in alerts_until(d["alerts"], d["score"], i):
            key = f"{chan}:{r['start']}"
            injected = bool(clip_segments(d.get("injected", []), r["start"], r["end"]))
            rows.append({"chan": chan, "key": key, "acked": key in acked, "injected": injected, **r})
    return sorted(rows, key=lambda r: (r["start"], r["chan"]), reverse=True)


def view_window(cursor, view=VIEW):
    """(lo, hi) x-range of a scrolling panel: the first `view` steps until the cursor fills
    them, then the last `view` steps up to the cursor."""
    lo = max(0, cursor - view + 1)
    return lo, lo + view - 1


def clip_segments(segments, lo, hi):
    """The parts of inclusive (start, end) segments that fall inside [lo, hi]."""
    return [(max(s, lo), min(e, hi)) for s, e in segments if s <= hi and e >= lo]


def advance(state, event, n, value=None):
    """Playback state {cursor, playing, speed} after an event over n steps.

    'tick' moves a playing cursor by speed and pauses at the last step; 'toggle' plays or
    pauses, restarting from 0 at the end; 'seek' and 'speed' set the cursor or speed to value.
    """
    cursor, playing, speed = state["cursor"], state["playing"], state["speed"]
    last = n - 1
    if event == "tick" and playing:
        cursor = min(cursor + speed, last)
        playing = cursor < last
    elif event == "toggle":
        if not playing and cursor >= last:
            cursor = 0
        playing = not playing
    elif event == "seek":
        cursor = int(min(max(value, 0), last))
    elif event == "speed":
        speed = int(value)
    return {"cursor": cursor, "playing": playing, "speed": speed}


def f_beta(precision, recall, beta=0.5):
    """F-beta; NaN if either input is NaN, 0 if both are 0."""
    if np.isnan(precision) or np.isnan(recall):
        return np.nan
    b2 = beta ** 2
    denom = b2 * precision + recall
    return (1 + b2) * precision * recall / denom if denom else 0.0


def running_metrics(alerts, sequences, classes, y, i):
    """Event metrics over steps 0..i, counting only labeled events that have started.

    Precision is NaN before any alert or hit, recall NaN before any event starts.
    """
    n = i + 1
    started = [((s, min(e, i)), c) for (s, e), c in zip(sequences, classes) if s <= i]
    if started:
        seqs, cls = zip(*started)
        events, m = event_metrics(alerts[:n], list(seqs), list(cls), y[:n])
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        latency = float(events.latency.mean())
    else:
        tp, fn = 0, 0
        fp = sum(not y[s:e + 1].any() for s, e in alert_segments(alerts[:n]))
        latency = np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f05": f_beta(precision, recall), "mean_latency": latency}
