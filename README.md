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
