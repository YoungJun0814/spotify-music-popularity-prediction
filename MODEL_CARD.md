# Model Card: Spotify Music Popularity Classifier

## Model Summary

This project classifies whether a track belongs to the upper quartile of the
cleaned dataset's Spotify popularity-score distribution. The portfolio-facing
model is a class-weighted Keras neural network using audio features and genre.
Logistic-regression, random-forest, audio-only, and majority-class models are
retained as benchmarks.

This is a cross-sectional classifier. It is not a future-hit forecast and does
not estimate the causal effect of changing a musical characteristic.

| Item | Value |
|---|---|
| Model family | Dense neural network with dropout and sigmoid output |
| Input families | Audio descriptors, engineered duration/tempo features, and track genre |
| Output | Probability-like score and binary class at the pipeline operating threshold |
| Positive label | `popularity >= 49` |
| Training safeguards | Class weights, early stopping, train-fitted preprocessing |
| Main comparison metric | F1, supported by PR-AUC and ROC-AUC |

## Intended Use

- Educational analysis of imbalanced binary classification.
- Comparison of linear, tree-based, and neural approaches on shared test data.
- Exploratory catalog screening when predictions remain subject to human review.
- Demonstration of leakage controls and group-based generalization auditing.

## Non-Intended Use

- Predicting whether an unreleased song will become a hit.
- Ranking artists, allocating marketing budgets, or making contractual decisions.
- Inferring that genre or audio characteristics cause popularity.
- Comparing performance across time, platforms, or countries without new validation.
- Using the score as a calibrated probability of commercial success.

## Data and Target

The source is the [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).
The pipeline removes duplicate `track_id` values and incomplete rows, leaving
89,741 tracks from 114,000 raw records. The binary target uses the cleaned-data
75th percentile, producing a threshold of 49 and a positive-class rate of
25.09%. These facts are stored in [`reports/data_summary.json`](reports/data_summary.json).

The target is dataset-relative. A track labeled `popular` here is not guaranteed
to satisfy a stable business or industry definition of popularity.

## Features and Leakage Controls

The model uses audio descriptors, engineered duration and tempo variables, and
genre. The following identity or target-bearing fields are excluded:

- `popularity`, except when constructing the target.
- `track_id`, `track_name`, `artists`, and `album_name`.
- Duplicate track IDs, which are removed before splitting.

Numeric scaling and categorical encoding are fitted on training data through
scikit-learn preprocessing pipelines. A secondary split groups tracks by the
first credited artist to prevent primary-artist overlap.

## Evaluation

### Random-Track Holdout

The main evaluation is a shared stratified 80/20 track split with random state
42. Results come from [`reports/model_metrics.csv`](reports/model_metrics.csv).

| Model | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| Keras, audio + genre | **0.622** | **0.668** | **0.854** |
| Logistic regression, audio + genre | 0.594 | 0.609 | 0.830 |
| Random forest, audio + genre | 0.567 | 0.624 | 0.817 |
| Logistic regression, audio only | 0.425 | 0.348 | 0.632 |

### Unseen-Artist Audit

The group audit uses 14,083 primary artists for training and 3,557 disjoint
primary artists for testing. Primary-artist overlap is `0`, as recorded in
[`reports/artist_holdout_diagnostics.json`](reports/artist_holdout_diagnostics.json).
Results come from [`reports/model_metrics_artist_holdout.csv`](reports/model_metrics_artist_holdout.csv).

| Model | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| Logistic regression, audio + genre | **0.587** | 0.588 | **0.826** |
| Random forest, audio + genre | 0.552 | **0.598** | 0.803 |

The neural model is not included in the artist audit. The audit groups a
multi-artist track by its first credited artist, so indirect collaboration
connections may remain.

## Known Limitations and Risks

- Popularity is a platform score observed at one point, not a time-indexed outcome.
- Release timing, playlist placement, promotion, artist reputation, and social trends are absent.
- Genre is highly predictive and may encode catalog composition or platform exposure.
- Dataset construction can make some genres appear systematically more popular.
- Neither holdout evaluates temporal drift or out-of-platform generalization.
- TensorFlow training may vary slightly across hardware despite fixed seeds.
- No subgroup fairness claim is made because relevant demographic attributes and a valid fairness use case are unavailable.

## Reproducibility and Governance

Run `python src/music_popularity_pipeline.py` after placing the source CSV at
`data/raw/dataset.csv`. The pipeline exports metrics, figures, error examples,
and split diagnostics. Run `python -m pytest -q` to check cleaning, leakage,
split, metric, and model-card invariants.

Any future model update should refresh this card when the target, data snapshot,
feature set, split design, operating threshold, or headline metrics change.
