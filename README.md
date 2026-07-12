# Spotify Music Popularity Prediction

[![Tests](https://github.com/YoungJun0814/spotify-music-popularity-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/YoungJun0814/spotify-music-popularity-prediction/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A leakage-aware machine learning pipeline for classifying Spotify tracks as popular from audio features and genre, with an unseen-artist generalization audit.

![Model comparison by F1-score](figures/model_comparison_f1.png)

## Overview

This project asks whether measurable musical characteristics can distinguish popular tracks from less popular ones. It compares a majority-class baseline, logistic regression, random forest, and a Keras neural network on the [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).

The task is a cross-sectional classification problem. It does not claim to forecast future hits or establish that audio characteristics cause popularity.

## Key Results

- 114,000 raw rows reduced to 89,741 unique, complete tracks.
- Popularity threshold: Spotify score `>= 49`, the 75th percentile after deduplication.
- Positive class rate: 25.09%.
- Best holdout F1-score: 0.622 from the Keras neural network.
- Best holdout ROC-AUC: 0.854 from the Keras neural network.
- Unseen-artist logistic-regression F1-score: 0.587 with zero primary-artist overlap.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Keras neural network, audio + genre | 0.758 | 0.512 | 0.793 | **0.622** | **0.668** | **0.854** |
| Logistic regression, audio + genre | 0.730 | 0.477 | 0.789 | 0.594 | 0.609 | 0.830 |
| Random forest, audio + genre | 0.712 | 0.455 | 0.753 | 0.567 | 0.624 | 0.817 |
| Logistic regression, audio only | 0.583 | 0.325 | 0.614 | 0.425 | 0.348 | 0.632 |
| Majority-class baseline | 0.749 | 0.000 | 0.000 | 0.000 | 0.251 | 0.500 |

Metrics come from a stratified 80/20 holdout split with random state 42. F1 is emphasized because the positive class represents approximately one quarter of the data.

## Unseen-Artist Audit

A random track split can place different songs by the same artist in both training and test data. The secondary audit therefore uses a stratified group split on the first credited artist: 14,083 primary artists are used for training and 3,557 different primary artists are held out for testing.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression, audio + genre | 0.718 | 0.461 | **0.807** | **0.587** | 0.588 | **0.826** |
| Random forest, audio + genre | 0.699 | 0.437 | 0.748 | 0.552 | **0.598** | 0.803 |
| Majority-class baseline | 0.752 | 0.000 | 0.000 | 0.000 | 0.248 | 0.500 |

![Unseen-artist model comparison](figures/model_comparison_artist_holdout.png)

This is a stricter catalog-generalization check, not a time forecast. Multi-artist credits are grouped by the first credited artist, so collaboration-network leakage cannot be ruled out completely.

## Method

1. Validate the required schema and remove duplicate `track_id` values.
2. Create a binary target from the cleaned popularity-score distribution.
3. Engineer duration, tempo-group, and interaction features.
4. Standardize numeric features and one-hot encode categorical features.
5. Train class-balanced linear, tree-based, and neural models.
6. Evaluate all models on the same untouched holdout set.
7. Export metrics, diagnostic plots, feature importance, and error examples.

### Leakage Controls

- `popularity` is used only to define the target and is excluded from model inputs.
- `track_id`, `track_name`, `artists`, and `album_name` are excluded from predictive features.
- Duplicate tracks are removed before the train/test split.
- Every model uses the same split for a fair comparison.
- The secondary artist holdout has zero overlap in primary-artist groups between training and test data.

## Diagnostics

| ROC curves | Keras confusion matrix |
|---|---|
| ![ROC curves](figures/roc_curve.png) | ![Keras confusion matrix](figures/confusion_matrix_keras.png) |

Additional exploratory and evaluation figures are available in [`figures/`](figures/). Machine-readable results are stored in [`reports/`](reports/).

## Repository Structure

```text
.
|-- data/raw/              # Dataset placement instructions; raw data is ignored
|-- figures/               # EDA and model-evaluation plots
|-- notebooks/             # Reproducible analysis notebook
|-- reports/               # Metrics and diagnostic tables
|-- src/                   # End-to-end Python pipeline
|-- tests/                 # Unit tests for cleaning and feature logic
|-- requirements.txt
`-- README.md
```

## Reproduce the Analysis

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/YoungJun0814/spotify-music-popularity-prediction.git
cd spotify-music-popularity-prediction
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS or Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the Kaggle dataset and place it at `data/raw/dataset.csv`. With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
python -m pip install kaggle
kaggle datasets download -d maharshipandya/-spotify-tracks-dataset -p data/raw --unzip
```

Run the pipeline:

```bash
python src/music_popularity_pipeline.py
```

The run writes processed data to `data/processed/`, the trained neural model to `models/`, figures to `figures/`, and evaluation tables to `reports/`. Raw data, processed data, and model binaries are intentionally excluded from Git.

The main metrics are written to `reports/model_metrics.csv`; unseen-artist results and split diagnostics are written to `reports/model_metrics_artist_holdout.csv` and `reports/artist_holdout_diagnostics.json`.

Run the focused test suite with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The development requirements intentionally omit TensorFlow so the unit tests stay lightweight. Install `requirements.txt` when you want to run the full training pipeline.

## Limitations

- Spotify popularity is a platform score observed at one point in time, not a future-hit label.
- Marketing, playlist placement, artist reputation, release timing, and social trends are unavailable.
- Genre adds strong contextual signal and may not generalize equally across catalogs or periods.
- The artist audit groups multi-artist tracks by first credited artist and does not remove every possible collaborator connection.
- The dataset has no release-date snapshot, so neither split measures future popularity drift.
- TensorFlow results can vary slightly across hardware despite fixed random seeds.

## License

The source code is released under the [MIT License](LICENSE). The dataset is not redistributed here; its separate ODbL-1.0 terms are described on the Kaggle source page.
