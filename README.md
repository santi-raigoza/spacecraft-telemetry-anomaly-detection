# Spacecraft Telemetry Anomaly Detection

Unsupervised anomaly detection on NASA spacecraft telemetry. The project covers the full path from data to a live demo: exploratory notebooks, detectors and features, an evaluation pipeline, and a mission-control-style dashboard. The dashboard replays test telemetry, raises alerts, and lets you inject your own anomalies to see whether the model catches them.

## Goals

The goal is an unsupervised system that detects anomalies in spacecraft telemetry. Each model learns what normal behavior looks like for one sensor channel, using only unlabeled training data, and flags new readings that deviate from it.

The system takes a window of recent telemetry as input and outputs an anomaly score. That score is compared against a threshold to decide whether to raise an alert.

## Data

This project uses the [NASA Anomaly Detection Dataset SMAP & MSL](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl). The data originally comes from NASA JPL's [telemanom](https://github.com/khundman/telemanom) project.

The dataset holds real, anonymized telemetry from 82 sensor channels on two missions:

- **SMAP**: the Soil Moisture Active Passive satellite
- **MSL**: the Mars Science Laboratory Curiosity rover

Each channel has its own training file, which is mostly normal data, and its own test file, which contains anomalies. Labels (`labeled_anomalies.csv`) are used only for evaluation, never for training.

## What the project covers

### Approach

- **Sliding windows:** one model per channel, trained on 64-step windows of that channel's training data.
- **Causal scoring:** each window's score belongs to its last step, so it never uses future data. The first 63 test steps have no score.
- **Thresholds without labels:** the last 20% of the training data is held out as a validation split. The alert threshold is the 99th percentile of the validation scores.
- **Detectors:** Isolation Forest (the baseline), k-means, PCA, an autoencoder, and a run-length rule. All of them share one `fit` / `score` interface.
- **Feature sets:** raw window values, first differences, a 5-column movement summary (std, mean absolute diff, fraction of flat steps, longest and current flat run), and raw + summary combined.
- **Evaluation:** event-level precision, recall and F1, where each alert run that touches no labeled anomaly counts as one false positive. Point-wise metrics, ROC-AUC and detection latency are reported too.

### Notebooks

| Notebook | What it does |
|---|---|
| `01_eda_single_channel` | Surveys every channel and label, picks `P-1` as the first channel and a set of candidate tuning channels, and studies `P-1` in detail. |
| `02_models_single_channel` | Runs all four detectors on raw windows of `P-1`, then sweeps their hyperparameters. Every setting misses `P-1`'s anomalies (AUC below 0.5): they are flatlines, which look normal to raw windows. |
| `03_features_single_channel` | Adds movement features. `summary` + k-means catches all 3 `P-1` anomalies with 0 false positives. The same features hurt on `C-1` and `T-1`, whose anomalies change level or shape instead. Saves the `P-1` model for the dashboard. |

### Dashboard

A replay of the test telemetry as a simulated live feed. It shows:

- scrolling telemetry and anomaly score plots, with labeled anomalies shaded
- a status light for each channel, grouped by spacecraft
- a live anomaly score gauge
- an alert log with acknowledgements
- running precision, recall, F0.5, TP/FP/FN counts and mean detection latency
- a 3D model of the spacecraft, framed in the current status color (optional download, see below)

You can **inject synthetic anomalies** into a channel: spikes, flatlines, drifts, level shifts, or noise. The channel is rescored with the injections applied, and each injection reports whether it was detected and how quickly.

Only channels with a saved model are live. Right now that is `P-1`; the rest show as inactive.

## Repository layout

```
src/tad/          the library
  data.py           load channels and labels
  windows.py        sliding windows and score alignment
  features.py       feature sets
  detectors.py      Isolation Forest, k-means, PCA, autoencoder, run-length rule
  pipeline.py       fit, threshold and evaluate one detector
  metrics.py        event-level and point-wise metrics
  inject.py         synthetic anomalies
  replay.py         data layer for the dashboard
notebooks/        the three notebooks above
dashboard/        the Dash app (app.py), its figures, styles, and the 3D model fetcher
tests/            pytest tests
archive/          the dataset (gitignored)
models/           saved model bundles (gitignored)
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it if needed).

```bash
uv sync
```

Download the dataset from Kaggle and extract it to `archive/` so that these exist:

```
archive/labeled_anomalies.csv
archive/data/data/train/<channel>.npy
archive/data/data/test/<channel>.npy
```

## Running

### Notebooks

```bash
uv run jupyter lab
```

Run them in order. Notebook 03 ends by saving `models/P-1_summary_kmeans.joblib`, which the dashboard needs.

### Dashboard

1. Make sure `models/` holds at least one model bundle. Run notebook 03 to create it.
2. Optionally, download the spacecraft 3D models (~20 MB, saved to `dashboard/assets/models/`):

   ```bash
   uv run python dashboard/fetch_models.py
   ```

3. Start the app and open http://127.0.0.1:8050:

   ```bash
   uv run python dashboard/app.py
   ```

Using it:

- **Play / pause** with the play button, pick a speed (1×, 5×, 20×, 50× steps per tick), or drag the timeline to jump.
- **Select a channel** by clicking its tile in the channel grid.
- **Acknowledge alerts** one at a time or all at once. Unacknowledged alerts show on the header bell.
- **Inject an anomaly** with the inject button in the header: choose a kind, how many steps ahead it starts, its duration and its magnitude (in multiples of the signal's std), check the preview, and apply. Applied injections can be removed one by one or cleared. `Esc` closes the drawer.
- **Toggle the bands** for labeled and injected anomalies in the telemetry panel's legend.

### Tests

```bash
uv run pytest
```

## Next steps

- Tune and save models for more channels, so more of the dashboard goes live.
- Run raw and summary detectors side by side, alerting when either fires.
- Compare other threshold rules, such as the validation max or mean + kσ.
- Test the movement features on channels not used to design them, such as `G-1` and `S-1`, which also have long flatlines.
