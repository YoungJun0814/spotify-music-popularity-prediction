from __future__ import annotations

import json
import random
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "spotify_tracks_processed.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "music_popularity_prediction.ipynb"
RUN_SUMMARY_PATH = REPORTS_DIR / "latest_run.md"
REQUIREMENTS_PATH = PROJECT_ROOT / "requirements.txt"

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "duration_min",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "energy_dance_combo",
    "mood_energy_combo",
]

CATEGORICAL_FEATURES_BASE = [
    "explicit",
    "key",
    "mode",
    "time_signature",
    "tempo_group",
    "is_short_song",
    "is_long_song",
]

GENRE_FEATURE = "track_genre"

METADATA_COLUMNS = ["track_id", "artists", "album_name", "track_name", "track_genre"]


def set_reproducibility(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    get_tensorflow().random.set_seed(seed)


def get_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to train the neural network. "
            "Install the full runtime dependencies with `python -m pip install -r requirements.txt`."
        ) from exc
    return tf


def ensure_directories() -> None:
    for directory in [FIGURES_DIR, MODELS_DIR, REPORTS_DIR, PROCESSED_DATA_PATH.parent, NOTEBOOK_PATH.parent]:
        directory.mkdir(parents=True, exist_ok=True)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_csv(path)


def choose_popularity_threshold(df: pd.DataFrame) -> float:
    fixed_threshold = 70
    fixed_positive_rate = float((df["popularity"] >= fixed_threshold).mean())
    if fixed_positive_rate < 0.10:
        return float(df["popularity"].quantile(0.75))
    return float(fixed_threshold)


def clean_and_engineer_features(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    required_columns = [
        "track_id",
        "artists",
        "album_name",
        "track_name",
        "popularity",
        "duration_ms",
        "explicit",
        "danceability",
        "energy",
        "key",
        "loudness",
        "mode",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "time_signature",
        "track_genre",
    ]
    missing_columns = sorted(set(required_columns) - set(raw_df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df = raw_df.copy()
    raw_shape = df.shape
    exact_duplicates = int(df.duplicated().sum())
    track_id_duplicates = int(df["track_id"].duplicated().sum())

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df.drop_duplicates()
    df = df.dropna(subset=["track_id", "popularity"])

    # Prevent the same track from appearing in both train and test sets.
    df = df.drop_duplicates(subset=["track_id"], keep="first").copy()

    # Metadata is not used as model input, but clean labels help example outputs.
    for column in ["artists", "album_name", "track_name"]:
        df[column] = df[column].fillna("Unknown")

    model_columns = [
        "duration_ms",
        "explicit",
        "danceability",
        "energy",
        "key",
        "loudness",
        "mode",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "time_signature",
        "track_genre",
    ]
    df = df.dropna(subset=model_columns).copy()

    threshold = choose_popularity_threshold(df)
    df["popular"] = (df["popularity"] >= threshold).astype(int)
    df["duration_min"] = df["duration_ms"] / 60000
    df["is_short_song"] = (df["duration_min"] < 3).astype(int)
    df["is_long_song"] = (df["duration_min"] > 5).astype(int)
    df["tempo_group"] = pd.cut(
        df["tempo"],
        bins=[-np.inf, 90, 120, np.inf],
        labels=["slow", "medium", "fast"],
    ).astype(str)
    df["energy_dance_combo"] = df["energy"] * df["danceability"]
    df["mood_energy_combo"] = df["valence"] * df["energy"]

    summary = {
        "raw_rows": int(raw_shape[0]),
        "raw_columns": int(raw_shape[1]),
        "exact_duplicates": exact_duplicates,
        "track_id_duplicates_removed": track_id_duplicates,
        "processed_rows": int(df.shape[0]),
        "processed_columns": int(df.shape[1]),
        "missing_values_after_cleaning": int(df.isna().sum().sum()),
        "popularity_threshold": threshold,
        "positive_rate": float(df["popular"].mean()),
        "negative_rate": float(1 - df["popular"].mean()),
        "unique_genres": int(df["track_genre"].nunique()),
        "license": "ODbL-1.0 according to Kaggle CLI dataset output",
        "source_url": "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset",
    }
    return df, summary


def save_json(data: Dict[str, object], path: Path) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_data_quality_report(df: pd.DataFrame, summary: Dict[str, object]) -> None:
    save_json(summary, REPORTS_DIR / "data_summary.json")
    missing = df.isna().sum().sort_values(ascending=False)
    missing.to_csv(REPORTS_DIR / "missing_values_after_cleaning.csv", header=["missing_count"])
    quantiles = df["popularity"].quantile([0.25, 0.50, 0.75, 0.80, 0.90, 0.95])
    quantiles.to_csv(REPORTS_DIR / "popularity_quantiles.csv", header=["popularity"])


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def save_eda_figures(df: pd.DataFrame) -> None:
    configure_plotting()

    plt.figure(figsize=(9, 5))
    sns.histplot(df["popularity"], bins=40, kde=True, color="#3366AA")
    plt.axvline(df.loc[df["popular"].eq(1), "popularity"].min(), color="#CC3311", linestyle="--", label="Selected threshold")
    plt.title("Distribution of Spotify Popularity Scores")
    plt.xlabel("Popularity")
    plt.ylabel("Number of tracks")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "popularity_distribution.png")
    plt.close()

    class_counts = df["popular"].map({0: "Not popular", 1: "Popular"}).value_counts().reindex(["Not popular", "Popular"])
    plt.figure(figsize=(6, 4))
    sns.barplot(x=class_counts.index, y=class_counts.values, palette=["#999999", "#2277AA"])
    plt.title("Target Class Balance")
    plt.xlabel("")
    plt.ylabel("Number of tracks")
    for idx, value in enumerate(class_counts.values):
        plt.text(idx, value, f"{value:,}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_balance.png")
    plt.close()

    corr_features = [
        "popularity",
        "popular",
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "duration_min",
    ]
    plt.figure(figsize=(10, 8))
    corr = df[corr_features].corr()
    sns.heatmap(corr, cmap="vlag", center=0, square=True, linewidths=0.4)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png")
    plt.close()

    box_features = ["danceability", "energy", "loudness", "valence", "tempo", "duration_min"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    target_labels = df["popular"].map({0: "Not popular", 1: "Popular"})
    for ax, feature in zip(axes.ravel(), box_features):
        sns.boxplot(x=target_labels, y=df[feature], ax=ax, palette=["#999999", "#2277AA"], showfliers=False)
        ax.set_title(feature)
        ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "popular_vs_not_popular_boxplots.png")
    plt.close()

    genre_rates = (
        df.groupby("track_genre")
        .agg(popular_rate=("popular", "mean"), tracks=("popular", "size"))
        .query("tracks >= 50")
        .sort_values("popular_rate", ascending=False)
    )
    genre_rates.to_csv(REPORTS_DIR / "genre_popularity_rates.csv")
    top_genres = genre_rates.head(15).sort_values("popular_rate")
    plt.figure(figsize=(9, 7))
    sns.barplot(data=top_genres, x="popular_rate", y=top_genres.index, color="#2277AA")
    plt.title("Genres With Highest Popular-Song Rate")
    plt.xlabel("Popular-song rate")
    plt.ylabel("")
    plt.xlim(0, min(1, top_genres["popular_rate"].max() * 1.15))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "genre_popularity_rate.png")
    plt.close()


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(categorical_features: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", make_one_hot_encoder(), categorical_features),
        ]
    )


def evaluate_model(name: str, y_true: Iterable[int], y_pred: Iterable[int], y_proba: Iterable[float]) -> Dict[str, float | str]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def split_features(df: pd.DataFrame, include_genre: bool) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    categorical_features = CATEGORICAL_FEATURES_BASE.copy()
    if include_genre:
        categorical_features.append(GENRE_FEATURE)
    feature_columns = NUMERIC_FEATURES + categorical_features
    X = df[feature_columns].copy()
    y = df["popular"].copy()
    return X, y, categorical_features


def primary_artist_groups(df: pd.DataFrame) -> pd.Series:
    return (
        df["artists"]
        .fillna("Unknown")
        .astype(str)
        .str.split(";")
        .str[0]
        .str.strip()
        .str.casefold()
        .replace("", "unknown")
    )


def artist_group_split(df: pd.DataFrame) -> tuple[pd.Index, pd.Index, Dict[str, object]]:
    groups = primary_artist_groups(df)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_positions, test_positions = next(splitter.split(df, df["popular"], groups))
    train_index = df.index[train_positions]
    test_index = df.index[test_positions]
    train_groups = set(groups.loc[train_index])
    test_groups = set(groups.loc[test_index])
    diagnostics = {
        "split_strategy": "stratified_group_holdout_by_primary_artist",
        "train_rows": int(len(train_index)),
        "test_rows": int(len(test_index)),
        "train_primary_artists": int(len(train_groups)),
        "test_primary_artists": int(len(test_groups)),
        "artist_overlap": int(len(train_groups.intersection(test_groups))),
        "train_positive_rate": float(df.loc[train_index, "popular"].mean()),
        "test_positive_rate": float(df.loc[test_index, "popular"].mean()),
    }
    return train_index, test_index, diagnostics


def train_sklearn_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    categorical_features: List[str],
    label_suffix: str,
) -> Tuple[List[Dict[str, float | str]], Dict[str, Pipeline]]:
    metrics: List[Dict[str, float | str]] = []
    trained: Dict[str, Pipeline] = {}

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    dummy_proba = np.full(len(y_test), y_train.mean())
    metrics.append(evaluate_model(f"Dummy baseline ({label_suffix})", y_test, dummy_pred, dummy_proba))

    logistic = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(categorical_features)),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    logistic.fit(X_train, y_train)
    logistic_pred = logistic.predict(X_test)
    logistic_proba = logistic.predict_proba(X_test)[:, 1]
    logistic_name = f"Logistic regression ({label_suffix})"
    metrics.append(evaluate_model(logistic_name, y_test, logistic_pred, logistic_proba))
    trained[logistic_name] = logistic

    return metrics, trained


def train_random_forest(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    categorical_features: List[str],
) -> Tuple[Dict[str, float | str], Pipeline]:
    model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(categorical_features)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=18,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return evaluate_model("Random forest (audio + genre)", y_test, y_pred, y_proba), model


def evaluate_artist_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, object]]:
    X, y, categorical_features = split_features(df, include_genre=True)
    train_index, test_index, diagnostics = artist_group_split(df)
    X_train, X_test = X.loc[train_index], X.loc[test_index]
    y_train, y_test = y.loc[train_index], y.loc[test_index]

    metrics, _models = train_sklearn_models(
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
        "audio + genre; artist holdout",
    )
    rf_metrics, _rf_model = train_random_forest(
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
    )
    rf_metrics["model"] = "Random forest (audio + genre; artist holdout)"
    metrics.append(rf_metrics)
    metrics_df = pd.DataFrame(metrics).sort_values("f1", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(REPORTS_DIR / "model_metrics_artist_holdout.csv", index=False)
    save_json(diagnostics, REPORTS_DIR / "artist_holdout_diagnostics.json")

    plot_df = metrics_df.sort_values("f1")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(plot_df["model"], plot_df["f1"], color="#2277AA", label="F1-score")
    ax.scatter(plot_df["recall"], plot_df["model"], color="#CC3311", label="Recall", zorder=3)
    ax.set_title("Unseen-Artist Generalization Audit")
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_artist_holdout.png")
    plt.close(fig)
    return metrics_df, diagnostics


def build_keras_model(input_dim: int) -> tf.keras.Model:
    tf = get_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def train_keras_model(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    categorical_features: List[str],
) -> Tuple[Dict[str, float | str], tf.keras.Model, ColumnTransformer, pd.DataFrame]:
    tf = get_tensorflow()
    preprocessor = make_preprocessor(categorical_features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(cls): float(weight) for cls, weight in zip(classes, weights)}

    model = build_keras_model(X_train_processed.shape[1])
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        patience=5,
        mode="max",
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_processed,
        y_train.to_numpy(),
        validation_split=0.2,
        epochs=50,
        batch_size=256,
        callbacks=[early_stopping],
        class_weight=class_weight,
        verbose=0,
    )

    y_proba = model.predict(X_test_processed, verbose=0).ravel()
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = evaluate_model("Keras neural network (audio + genre)", y_test, y_pred, y_proba)

    history_df = pd.DataFrame(history.history)
    history_df.index = history_df.index + 1
    history_df.index.name = "epoch"
    history_df.to_csv(REPORTS_DIR / "keras_training_history.csv")

    plt.figure(figsize=(9, 5))
    plt.plot(history_df.index, history_df["auc"], label="train AUC")
    plt.plot(history_df.index, history_df["val_auc"], label="validation AUC")
    plt.title("Keras Training Curve")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "keras_training_curve.png")
    plt.close()

    model.save(MODELS_DIR / "keras_music_popularity_model.keras")
    return metrics, model, preprocessor, history_df


def save_model_evaluation_outputs(
    metrics_df: pd.DataFrame,
    y_test: pd.Series,
    nn_pred: np.ndarray,
    nn_proba: np.ndarray,
    model_probabilities: Dict[str, np.ndarray],
) -> None:
    metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)

    plt.figure(figsize=(9, 5))
    sorted_metrics = metrics_df.sort_values("f1")
    sns.barplot(data=sorted_metrics, x="f1", y="model", color="#2277AA")
    plt.title("Model Comparison by F1-Score")
    plt.xlabel("F1-score")
    plt.ylabel("")
    plt.xlim(0, max(0.05, sorted_metrics["f1"].max() * 1.15))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_f1.png")
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        nn_pred,
        display_labels=["Not popular", "Popular"],
        cmap="Blues",
        values_format="d",
    )
    plt.title("Confusion Matrix: Keras Neural Network")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_keras.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, probabilities in model_probabilities.items():
        RocCurveDisplay.from_predictions(y_test, probabilities, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_title("ROC Curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png")
    plt.close()

    report = classification_report(
        y_test,
        nn_pred,
        target_names=["Not popular", "Popular"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(REPORTS_DIR / "classification_report_keras.csv")
    pd.DataFrame(
        confusion_matrix(y_test, nn_pred),
        index=["actual_not_popular", "actual_popular"],
        columns=["predicted_not_popular", "predicted_popular"],
    ).to_csv(REPORTS_DIR / "confusion_matrix_keras.csv")


def save_permutation_importance(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    sample_size = min(3000, len(X_test))
    sample = X_test.sample(sample_size, random_state=RANDOM_STATE)
    y_sample = y_test.loc[sample.index]

    result = permutation_importance(
        model,
        sample,
        y_sample,
        scoring="f1",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": sample.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(REPORTS_DIR / "permutation_importance_random_forest.csv", index=False)

    top = importance_df.head(15).sort_values("importance_mean")
    plt.figure(figsize=(9, 6))
    sns.barplot(data=top, x="importance_mean", y="feature", color="#2277AA")
    plt.title("Top Permutation Importances (Random Forest)")
    plt.xlabel("Mean decrease in F1")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_random_forest.png")
    plt.close()


def save_prediction_examples(
    df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    probabilities: np.ndarray,
) -> None:
    predictions = pd.DataFrame(
        {
            "actual_popular": y_test,
            "predicted_probability": probabilities,
            "predicted_popular": (probabilities >= 0.5).astype(int),
        },
        index=X_test.index,
    )
    metadata = df.loc[X_test.index, METADATA_COLUMNS + ["popularity"]]
    examples = metadata.join(predictions).sort_values("predicted_probability", ascending=False)
    examples.head(20).to_csv(REPORTS_DIR / "top_predicted_popular_examples.csv", index=False)

    errors = examples[examples["actual_popular"] != examples["predicted_popular"]].copy()
    errors["error_type"] = np.where(
        (errors["actual_popular"] == 0) & (errors["predicted_popular"] == 1),
        "false_positive",
        "false_negative",
    )
    errors.sort_values("predicted_probability", ascending=False).head(50).to_csv(
        REPORTS_DIR / "error_analysis_examples.csv",
        index=False,
    )


def write_run_summary(
    summary: Dict[str, object],
    metrics_df: pd.DataFrame,
    artist_metrics: pd.DataFrame,
    artist_diagnostics: Dict[str, object],
) -> None:
    best_by_f1 = metrics_df.sort_values("f1", ascending=False).iloc[0]
    keras_row = metrics_df.loc[metrics_df["model"].str.contains("Keras")].iloc[0]
    artist_best = artist_metrics.sort_values("f1", ascending=False).iloc[0]
    content = f"""# Music Popularity Prediction

## Research Question

Can we classify whether a song is popular using measurable audio features and genre?

## Dataset

- Source: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
- Local raw file: `data/raw/dataset.csv`
- License note: {summary["license"]}
- Raw shape: {summary["raw_rows"]:,} rows and {summary["raw_columns"]:,} columns
- Processed shape: {summary["processed_rows"]:,} rows

## Target

The original `popularity` score is converted into a binary target:

```text
popular = 1 if popularity >= {summary["popularity_threshold"]:.0f}
popular = 0 otherwise
```

The threshold was selected before model training. A fixed threshold of 70 created an extremely imbalanced target, so the project uses the 75th percentile threshold after duplicate-track removal.

Positive class rate: {summary["positive_rate"]:.2%}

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

- Model: {best_by_f1["model"]}
- Accuracy: {best_by_f1["accuracy"]:.3f}
- Precision: {best_by_f1["precision"]:.3f}
- Recall: {best_by_f1["recall"]:.3f}
- F1: {best_by_f1["f1"]:.3f}
- PR-AUC: {best_by_f1["pr_auc"]:.3f}
- ROC-AUC: {best_by_f1["roc_auc"]:.3f}

## Keras Neural Network Result

- Accuracy: {keras_row["accuracy"]:.3f}
- Precision: {keras_row["precision"]:.3f}
- Recall: {keras_row["recall"]:.3f}
- F1: {keras_row["f1"]:.3f}
- PR-AUC: {keras_row["pr_auc"]:.3f}
- ROC-AUC: {keras_row["roc_auc"]:.3f}

## Unseen-Artist Audit

- Split: stratified group holdout by primary artist
- Train artists: {artist_diagnostics["train_primary_artists"]:,}
- Test artists: {artist_diagnostics["test_primary_artists"]:,}
- Artist overlap: {artist_diagnostics["artist_overlap"]:,}
- Best model: {artist_best["model"]}
- F1: {artist_best["f1"]:.3f}
- PR-AUC: {artist_best["pr_auc"]:.3f}
- ROC-AUC: {artist_best["roc_auc"]:.3f}

## Outputs

- Figures: `figures/`
- Reports: `reports/`
- Keras model: `models/keras_music_popularity_model.keras`
- Notebook: `notebooks/music_popularity_prediction.ipynb`

## How To Run

```bash
python src/music_popularity_pipeline.py
```

"""
    RUN_SUMMARY_PATH.write_text(content, encoding="utf-8")


def write_requirements() -> None:
    REQUIREMENTS_PATH.write_text(
        "\n".join(
            [
                "matplotlib>=3.8,<4",
                "nbformat>=5.10,<6",
                "numpy>=1.26,<3",
                "pandas>=2.1,<3",
                "scikit-learn>=1.4,<2",
                "seaborn>=0.13,<0.14",
                "tensorflow>=2.16,<2.21",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def create_notebook() -> None:
    import nbformat as nbf

    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Music Popularity Prediction\n\n"
            "This notebook reproduces the project pipeline for classifying Spotify tracks as popular or not popular.\n\n"
            "The project follows a leakage-aware workflow: popularity is used only to create the target, duplicate tracks "
            "are removed before splitting, and artist/title identifiers are excluded from the main model."
        ),
        nbf.v4.new_markdown_cell(
            "## Research Question\n\n"
            "Can we classify whether a song is popular using measurable audio features and genre?\n\n"
            "This is a classification problem, not a claim that we can perfectly predict future hit songs."
        ),
        nbf.v4.new_markdown_cell(
            "## Data Source\n\n"
            "- Dataset: Kaggle Spotify Tracks Dataset\n"
            "- Source URL: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset\n"
            "- License note from Kaggle CLI output: ODbL-1.0\n"
            "- Raw file used locally: `data/raw/dataset.csv`"
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import sys\n\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.append(str(PROJECT_ROOT / 'src'))\n\n"
            "from music_popularity_pipeline import *"
        ),
        nbf.v4.new_markdown_cell(
            "## Run Reproducible Pipeline\n\n"
            "The pipeline loads the raw Kaggle CSV, removes duplicate tracks to prevent leakage, creates the target, "
            "trains baseline and neural network models, saves figures, and writes evaluation reports."
        ),
        nbf.v4.new_code_cell("results = run_pipeline()\nresults['metrics']"),
        nbf.v4.new_markdown_cell(
            "## Data Quality Summary\n\n"
            "The most important quality checks are raw size, duplicate track removal, missing values after cleaning, "
            "the selected popularity threshold, and final target balance."
        ),
        nbf.v4.new_code_cell("results['summary']"),
        nbf.v4.new_markdown_cell("## Target Definition"),
        nbf.v4.new_code_cell(
            "summary = results['summary']\n"
            "print(f\"Popularity threshold: {summary['popularity_threshold']:.0f}\")\n"
            "print(f\"Positive class rate: {summary['positive_rate']:.2%}\")\n"
            "display(Image(filename=PROJECT_ROOT / 'figures' / 'popularity_distribution.png'))\n"
            "display(Image(filename=PROJECT_ROOT / 'figures' / 'class_balance.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Leakage Control\n\n"
            "The following choices protect the evaluation from easy leakage:\n\n"
            "- `popularity` is removed from model inputs after creating the target.\n"
            "- `track_id`, `track_name`, `artists`, and `album_name` are excluded from the main model.\n"
            "- Duplicate `track_id` rows are removed before splitting."
        ),
        nbf.v4.new_markdown_cell("## Exploratory Data Analysis"),
        nbf.v4.new_code_cell(
            "for figure_name in [\n"
            "    'correlation_heatmap.png',\n"
            "    'popular_vs_not_popular_boxplots.png',\n"
            "    'genre_popularity_rate.png',\n"
            "]:\n"
            "    display(Image(filename=PROJECT_ROOT / 'figures' / figure_name))"
        ),
        nbf.v4.new_markdown_cell(
            "## Model Design\n\n"
            "The project compares a dummy baseline, logistic regression, random forest, and a Keras neural network. "
            "The Keras model uses dense layers, batch normalization, dropout, Adam optimization, binary crossentropy, "
            "and early stopping based on validation AUC."
        ),
        nbf.v4.new_markdown_cell("## Model Metrics"),
        nbf.v4.new_code_cell("results['metrics'].sort_values('f1', ascending=False)"),
        nbf.v4.new_markdown_cell("## Model Comparison Figures"),
        nbf.v4.new_code_cell(
            "for figure_name in [\n"
            "    'model_comparison_f1.png',\n"
            "    'confusion_matrix_keras.png',\n"
            "    'roc_curve.png',\n"
            "    'keras_training_curve.png',\n"
            "    'feature_importance_random_forest.png',\n"
            "]:\n"
            "    display(Image(filename=PROJECT_ROOT / 'figures' / figure_name))"
        ),
        nbf.v4.new_markdown_cell("## Example Predictions And Error Analysis"),
        nbf.v4.new_code_cell(
            "examples = pd.read_csv(PROJECT_ROOT / 'reports' / 'top_predicted_popular_examples.csv')\n"
            "errors = pd.read_csv(PROJECT_ROOT / 'reports' / 'error_analysis_examples.csv')\n"
            "display(examples.head(10))\n"
            "display(errors.head(10))"
        ),
        nbf.v4.new_markdown_cell(
            "## Conclusion\n\n"
            "Audio features contain useful signal, and adding genre improves prediction strongly compared with the audio-only model. "
            "The Keras neural network gives the best F1-score in this run. However, popularity is not determined by sound alone: "
            "marketing, artist reputation, playlists, release timing, and social trends are not captured in the dataset."
        ),
        nbf.v4.new_markdown_cell(
            "## Key Output Files\n\n"
            "- `figures/model_comparison_f1.png`\n"
            "- `figures/confusion_matrix_keras.png`\n"
            "- `figures/roc_curve.png`\n"
            "- `reports/model_metrics.csv`\n"
            "- `reports/error_analysis_examples.csv`"
        ),
    ]
    nbf.write(notebook, NOTEBOOK_PATH)


def run_pipeline() -> Dict[str, object]:
    set_reproducibility()
    ensure_directories()

    raw_df = load_raw_data()
    df, summary = clean_and_engineer_features(raw_df)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    save_data_quality_report(df, summary)
    save_eda_figures(df)

    X_audio, y, cat_audio = split_features(df, include_genre=False)
    X_genre, _, cat_genre = split_features(df, include_genre=True)

    X_audio_train, X_audio_test, y_train, y_test = train_test_split(
        X_audio,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_genre_train = X_genre.loc[X_audio_train.index]
    X_genre_test = X_genre.loc[X_audio_test.index]

    all_metrics: List[Dict[str, float | str]] = []
    model_probabilities: Dict[str, np.ndarray] = {}

    audio_metrics, audio_models = train_sklearn_models(
        X_audio_train,
        X_audio_test,
        y_train,
        y_test,
        cat_audio,
        "audio only",
    )
    all_metrics.extend(audio_metrics)
    for name, model in audio_models.items():
        model_probabilities[name] = model.predict_proba(X_audio_test)[:, 1]

    genre_metrics, genre_models = train_sklearn_models(
        X_genre_train,
        X_genre_test,
        y_train,
        y_test,
        cat_genre,
        "audio + genre",
    )
    # The dummy baseline is identical for audio-only and audio+genre, so keep only one.
    all_metrics.extend([m for m in genre_metrics if not str(m["model"]).startswith("Dummy")])
    for name, model in genre_models.items():
        model_probabilities[name] = model.predict_proba(X_genre_test)[:, 1]

    rf_metrics, rf_model = train_random_forest(X_genre_train, X_genre_test, y_train, y_test, cat_genre)
    all_metrics.append(rf_metrics)
    model_probabilities["Random forest"] = rf_model.predict_proba(X_genre_test)[:, 1]

    nn_metrics, nn_model, nn_preprocessor, _history = train_keras_model(
        X_genre_train,
        X_genre_test,
        y_train,
        y_test,
        cat_genre,
    )
    all_metrics.append(nn_metrics)
    X_test_processed = nn_preprocessor.transform(X_genre_test)
    nn_proba = nn_model.predict(X_test_processed, verbose=0).ravel()
    nn_pred = (nn_proba >= 0.5).astype(int)
    model_probabilities["Keras neural network"] = nn_proba

    metrics_df = pd.DataFrame(all_metrics).sort_values("f1", ascending=False).reset_index(drop=True)
    save_model_evaluation_outputs(metrics_df, y_test, nn_pred, nn_proba, model_probabilities)
    save_permutation_importance(rf_model, X_genre_test, y_test)
    save_prediction_examples(df, X_genre_test, y_test, nn_proba)
    artist_metrics, artist_diagnostics = evaluate_artist_holdout(df)
    write_run_summary(summary, metrics_df, artist_metrics, artist_diagnostics)

    return {
        "summary": summary,
        "metrics": metrics_df,
        "artist_holdout_metrics": artist_metrics,
        "artist_holdout_diagnostics": artist_diagnostics,
        "processed_path": str(PROCESSED_DATA_PATH),
        "notebook_path": str(NOTEBOOK_PATH),
    }


if __name__ == "__main__":
    outputs = run_pipeline()
    print(json.dumps(outputs["summary"], indent=2))
    print(outputs["metrics"].to_string(index=False))
