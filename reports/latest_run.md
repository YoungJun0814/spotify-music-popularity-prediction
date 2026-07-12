# Music Popularity Prediction

## Research Question

Can we classify whether a song is popular using measurable audio features and genre?

## Dataset

- Source: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
- Local raw file: `data/raw/dataset.csv`
- License note: ODbL-1.0 according to Kaggle CLI dataset output
- Raw shape: 114,000 rows and 21 columns
- Processed shape: 89,741 rows

## Target

The original `popularity` score is converted into a binary target:

```text
popular = 1 if popularity >= 49
popular = 0 otherwise
```

The threshold was selected before model training. A fixed threshold of 70 created an extremely imbalanced target, so the project uses the 75th percentile threshold after duplicate-track removal.

Positive class rate: 25.09%

## Leakage Control

- `popularity` is used only to create the target and is removed from the model inputs.
- `track_id`, `track_name`, `artists`, and `album_name` are excluded from the main model.
- Duplicate `track_id` rows are removed before splitting so the same track cannot appear in both train and test sets.

## Models

- Dummy baseline
- Logistic regression, audio-only
- Logistic regression, audio + genre
- Random forest, audio + genre
- Keras neural network, audio + genre

## Best Model By F1

- Model: Keras neural network (audio + genre)
- Accuracy: 0.758
- Precision: 0.512
- Recall: 0.793
- F1: 0.622
- PR-AUC: 0.668
- ROC-AUC: 0.854

## Keras Neural Network Result

- Accuracy: 0.758
- Precision: 0.512
- Recall: 0.793
- F1: 0.622
- PR-AUC: 0.668
- ROC-AUC: 0.854

## Unseen-Artist Audit

- Split: stratified group holdout by primary artist
- Train artists: 14,083
- Test artists: 3,557
- Artist overlap: 0
- Best model: Logistic regression (audio + genre; artist holdout)
- F1: 0.587
- PR-AUC: 0.588
- ROC-AUC: 0.826

## Outputs

- Figures: `figures/`
- Reports: `reports/`
- Keras model: `models/keras_music_popularity_model.keras`
- Notebook: `notebooks/music_popularity_prediction.ipynb`

## How To Run

```bash
python src/music_popularity_pipeline.py
```

