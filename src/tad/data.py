"""Load NASA SMAP/MSL channels and labels."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[2] / "archive"
TELEMETRY_COL = 0


def load_labels(archive=ARCHIVE):
    """Labels by chan_id, with parsed `sequences` and `classes`; duplicates dropped."""
    labels = pd.read_csv(Path(archive) / "labeled_anomalies.csv").drop_duplicates("chan_id").set_index("chan_id")
    labels["sequences"] = [[tuple(r) for r in ast.literal_eval(s)] for s in labels.anomaly_sequences]
    labels["classes"] = [[c.strip() for c in s.strip("[]").split(",")] for s in labels["class"]]
    return labels


def load_channel(chan, archive=ARCHIVE, col=TELEMETRY_COL):
    """(train, test) for one column of a channel."""
    data = Path(archive) / "data" / "data"
    train = np.load(data / "train" / f"{chan}.npy")[:, col]
    test = np.load(data / "test" / f"{chan}.npy")[:, col]
    return train, test


def split_train_val(x, val_frac):
    """(fit, val), with val the last `val_frac` of x."""
    n_fit = int(len(x) * (1 - val_frac))
    return x[:n_fit], x[n_fit:]


def label_mask(n, sequences):
    """True inside each inclusive (start, end) range."""
    mask = np.zeros(n, dtype=bool)
    for start, end in sequences:
        mask[start:end + 1] = True
    return mask
