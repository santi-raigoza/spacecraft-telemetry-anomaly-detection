# Spacecraft Telemetry Anomaly Detection

## Goals

The goal of this project is to build an unsupervised machine learning system that detects anomalies in spacecraft telemetry. Each model learns what normal behavior looks like for one sensor channel, using only unlabeled training data, and flags new readings that deviate from it.

The system takes a window of recent telemetry as input and outputs an anomaly score. That score is compared against a threshold to decide whether to raise an alert.

## Data

This project uses the [NASA Anomaly Detection Dataset SMAP & MSL](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl). The data originally comes from NASA JPL's [telemanom](https://github.com/khundman/telemanom) project.

The dataset holds real, anonymized telemetry from about 80 sensor channels on two missions:

- **SMAP**: the Soil Moisture Active Passive satellite
- **MSL**: the Mars Science Laboratory Curiosity rover

Each channel has its own training file, which is mostly normal data, and its own test file, which contains anomalies.

## Plan

I'll train one model per channel on sliding windows of that channel's training data. Isolation Forest is the baseline, compared against k-means, PCA, and an autoencoder. Each channel's alert threshold comes from its own training scores, so no labels are used in training.

I'll tune model hyperparameters (number of clusters, PCA components) and pipeline settings (window length, threshold) on a few channels, then apply them to all channels. Models are evaluated on precision, recall, and F1, and on how well they catch sudden spikes versus subtler changes in a signal's pattern.

The work happens in this order:

1. Take one channel through the whole pipeline in notebooks.
2. Build the dashboard.
3. Add more channels over time.

## Potential Extensions

An interactive dashboard styled like a mission-control console. It will replay the test telemetry as a simulated live feed and show:

- scrolling telemetry plots
- a status light for each channel
- a live anomaly score
- an alert log

Users will be able to inject their own anomalies (spikes, drifts, flatlines, or noise) into a chosen channel. They can then watch whether the model detects each one in real time, and how quickly.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                     # create .venv and install dependencies
uv run jupyter lab          # open the notebooks in notebooks/
uv run pytest               # run tests
```

Download the dataset and extract it to `archive/` so that `archive/labeled_anomalies.csv` and `archive/data/data/{train,test}/` exist.
