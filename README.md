# Spotify Music Popularity Prediction

[![Tests](https://github.com/YoungJun0814/spotify-music-popularity-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/YoungJun0814/spotify-music-popularity-prediction/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](src/music_popularity_pipeline.py)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](src/music_popularity_pipeline.py)
[![Data: Kaggle](https://img.shields.io/badge/Data-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A leakage-aware machine learning project that classifies Spotify tracks as popular from audio features and genre, then audits generalization on completely unseen primary artists.

**Project outputs:** [model card](MODEL_CARD.md) | [executed notebook](notebooks/music_popularity_prediction.ipynb) | [latest run summary](reports/latest_run.md) | [main metrics](reports/model_metrics.csv) | [artist-holdout metrics](reports/model_metrics_artist_holdout.csv)

![Model comparison by F1-score](figures/model_comparison_f1.png)

*The Keras model has the strongest F1 on the shared random-track holdout. This is cross-sectional classification, not a claim that the model can forecast future hits.*

## Research Question

> Can measurable audio characteristics and genre distinguish popular tracks from less popular tracks, and how much performance survives when every test artist is unseen during training?

## Project at a Glance

| Item | Design |
|---|---|
| Dataset | Spotify Tracks Dataset from Kaggle |
| Clean sample | 89,741 unique complete tracks from 114,000 raw rows |
| Target | `popularity >= 49`, the cleaned-sample 75th percentile |
| Class balance | 25.09% popular, 74.91% not popular |
| Main evaluation | Shared stratified 80/20 random-track holdout |
| Generalization audit | Stratified group holdout by first credited artist, with zero group overlap |
| Models | Majority baseline, logistic regression, random forest, and Keras neural network |
| Primary metrics | F1, PR-AUC, ROC-AUC, precision, recall, and accuracy |

## Key Findings

- The Keras audio-plus-genre model reaches F1 `0.622`, PR-AUC `0.668`, and ROC-AUC `0.854` on the random-track holdout.
- Logistic regression remains competitive at F1 `0.594`, making it a useful interpretable reference against the neural model.
- Audio-only logistic regression reaches only F1 `0.425`; genre supplies substantial additional catalog context.
- Under the stricter unseen-artist split, logistic-regression F1 falls slightly to `0.587` while ROC-AUC remains `0.826`.
- The zero-overlap artist audit reduces artist memorization risk, but first-artist grouping cannot remove every collaboration-network connection.

## Main Holdout Results

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Keras neural network, audio + genre | 0.758 | 0.512 | 0.793 | **0.622** | **0.668** | **0.854** |
| Logistic regression, audio + genre | 0.730 | 0.477 | 0.789 | 0.594 | 0.609 | 0.830 |
| Random forest, audio + genre | 0.712 | 0.455 | 0.753 | 0.567 | 0.624 | 0.817 |
| Logistic regression, audio only | 0.583 | 0.325 | 0.614 | 0.425 | 0.348 | 0.632 |
| Majority-class baseline | 0.749 | 0.000 | 0.000 | 0.000 | 0.251 | 0.500 |

All models use the same untouched holdout and random state 42. F1 and PR-AUC are emphasized because only about one quarter of tracks belong to the positive class; accuracy alone rewards the majority class too strongly.

## Unseen-Artist Generalization

A random track split can place different songs by the same artist in training and testing. The secondary audit therefore uses a stratified group split on the first credited artist: 14,083 primary artists are used for training and 3,557 different artists are held out for testing.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression, audio + genre | 0.718 | 0.461 | **0.807** | **0.587** | 0.588 | **0.826** |
| Random forest, audio + genre | 0.699 | 0.437 | 0.748 | 0.552 | **0.598** | 0.803 |
| Majority-class baseline | 0.752 | 0.000 | 0.000 | 0.000 | 0.248 | 0.500 |

![Unseen-artist model comparison](figures/model_comparison_artist_holdout.png)

*The audit measures catalog generalization to unseen primary artists. It remains a contemporaneous classification test rather than a temporal forecast.*

## What the Models Learn

<p align="center">
  <img src="figures/feature_importance_random_forest.png" alt="Random forest permutation importance" width="49%">
  <img src="figures/genre_popularity_rate.png" alt="Popular-track rate by genre" width="49%">
</p>

Permutation importance shows that `track_genre` is the largest contributor to the random forest's holdout F1. Genre-level popular-track rates also vary sharply in this dataset. These patterns are predictive associations and may partly reflect catalog construction, labeling, and platform exposure; they do not imply that changing genre causes popularity.

## Model Diagnostics

| ROC curves | Keras confusion matrix |
|---|---|
| ![ROC curves](figures/roc_curve.png) | ![Keras confusion matrix](figures/confusion_matrix_keras.png) |

The ROC view compares ranking quality across thresholds, while the confusion matrix shows the operating point used for the reported classification metrics. Additional class-balance, training-history, correlation, and distribution plots are available in [`figures/`](figures/).

## Leakage Controls

- `popularity` is used only to define the target and is excluded from model inputs.
- `track_id`, `track_name`, `artists`, and `album_name` are excluded from predictive features.
- Duplicate `track_id` rows are removed before any split.
- Main models use one shared holdout for direct comparison.
- The secondary audit enforces zero overlap in first-credited-artist groups.
- Preprocessing is fitted inside scikit-learn pipelines using training data only.

## Analytical Workflow

```mermaid
flowchart TD
    A["Kaggle Spotify track data"] --> B["Schema checks and track-ID deduplication"]
    B --> C["Define the 75th-percentile popularity target"]
    C --> D["Engineer audio, duration, tempo, and genre features"]
    D --> E["Shared stratified track split"]
    D --> F["Stratified primary-artist group split"]
    E --> G["Logistic regression and random forest"]
    E --> H["Class-weighted Keras network"]
    F --> I["Unseen-artist linear and tree audit"]
    G --> J["F1, PR-AUC, ROC-AUC, and diagnostics"]
    H --> J
    I --> J
    J --> K["Figures, reports, model, and notebook"]
```

## Method

1. Validate required columns and remove duplicate `track_id` values.
2. Select the target threshold before model training.
3. Engineer duration, tempo-group, and interaction features.
4. Standardize numeric features and one-hot encode categorical features.
5. Train class-balanced linear, tree-based, and neural models.
6. Evaluate models on shared untouched test data.
7. Export metrics, error examples, feature importance, and diagnostic plots.

The neural network uses dense layers with dropout, class weights, and early stopping. The unseen-artist audit intentionally remains lighter and compares the baseline, logistic regression, and random forest.

## Repository Structure

```text
.
|-- data/raw/              # Dataset placement instructions; raw data is ignored
|-- figures/               # EDA, model-comparison, and diagnostic plots
|-- notebooks/             # Executed reproducible analysis notebook
|-- reports/               # Metrics, diagnostics, importance, and error examples
|-- src/                   # End-to-end Python pipeline
|-- tests/                 # Cleaning, target, split, and feature tests
|-- MODEL_CARD.md          # Intended use, evaluation, risks, and governance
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

Download the dataset and place it at `data/raw/dataset.csv`. With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
python -m pip install kaggle
kaggle datasets download -d maharshipandya/-spotify-tracks-dataset -p data/raw --unzip
```

Run the pipeline:

```bash
python src/music_popularity_pipeline.py
```

The run writes processed data to `data/processed/`, the trained neural model to `models/`, figures to `figures/`, and evaluation tables to `reports/`. Raw data, processed data, and model binaries are intentionally excluded from Git.

Run the focused test suite with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Development requirements omit TensorFlow so CI remains lightweight. Install `requirements.txt` for the full training pipeline.

## Interpretation Limits

- Spotify popularity is a platform score observed at one point in time, not a future-hit label.
- Marketing, playlist placement, artist reputation, release timing, and social trends are unavailable.
- Genre is highly predictive here and may encode dataset composition or platform context that shifts across catalogs.
- The artist audit groups collaborations by first credited artist and cannot remove every network connection.
- No release-date snapshot is available, so neither split measures future popularity drift.
- The selected threshold is dataset-relative and does not define a universal standard of popularity.
- TensorFlow results can vary slightly across hardware despite fixed random seeds.

## License

Source code is released under the [MIT License](LICENSE). The dataset is not redistributed here; Kaggle CLI metadata identifies its separate license as ODbL-1.0.
