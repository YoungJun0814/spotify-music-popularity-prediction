from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from music_popularity_pipeline import (  # noqa: E402
    clean_and_engineer_features,
    artist_group_split,
    evaluate_model,
    load_raw_data,
    split_features,
)


def make_raw_frame() -> pd.DataFrame:
    rows = []
    for index, popularity in enumerate([5, 20, 40, 60, 80, 95]):
        rows.append(
            {
                "track_id": f"track-{index}",
                "artists": f"artist-{index}",
                "album_name": f"album-{index}",
                "track_name": f"song-{index}",
                "popularity": popularity,
                "duration_ms": 180_000 + index * 1_000,
                "explicit": bool(index % 2),
                "danceability": 0.4 + index * 0.02,
                "energy": 0.5 + index * 0.02,
                "key": index % 12,
                "loudness": -8.0 + index * 0.2,
                "mode": index % 2,
                "speechiness": 0.05,
                "acousticness": 0.2,
                "instrumentalness": 0.01,
                "liveness": 0.1,
                "valence": 0.5,
                "tempo": 100 + index,
                "time_signature": 4,
                "track_genre": "pop" if index % 2 else "rock",
            }
        )
    rows.append({**rows[0], "popularity": 10})
    return pd.DataFrame(rows)


def test_cleaning_removes_duplicate_tracks_and_builds_target() -> None:
    cleaned, summary = clean_and_engineer_features(make_raw_frame())

    assert len(cleaned) == 6
    assert cleaned["track_id"].is_unique
    assert summary["track_id_duplicates_removed"] == 1
    assert summary["missing_values_after_cleaning"] == 0
    assert summary["popularity_threshold"] == 70
    assert set(cleaned["popular"].unique()) == {0, 1}


def test_feature_split_excludes_target_and_identity_columns() -> None:
    cleaned, _ = clean_and_engineer_features(make_raw_frame())

    audio_features, target, _ = split_features(cleaned, include_genre=False)
    genre_features, _, _ = split_features(cleaned, include_genre=True)

    excluded = {"popularity", "popular", "track_id", "track_name", "artists", "album_name"}
    assert excluded.isdisjoint(audio_features.columns)
    assert "track_genre" not in audio_features.columns
    assert "track_genre" in genre_features.columns
    assert target.equals(cleaned["popular"])


def test_model_evaluation_returns_expected_metrics() -> None:
    metrics = evaluate_model(
        "example",
        y_true=np.array([0, 0, 1, 1]),
        y_pred=np.array([0, 1, 1, 1]),
        y_proba=np.array([0.1, 0.6, 0.8, 0.9]),
    )

    assert metrics["model"] == "example"
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_artist_group_split_has_no_primary_artist_overlap() -> None:
    raw = pd.concat([make_raw_frame()] * 5, ignore_index=True)
    raw["track_id"] = [f"track-{index}" for index in range(len(raw))]
    raw["artists"] = [f"artist-{index % 10}; collaborator-{index}" for index in range(len(raw))]
    cleaned, _ = clean_and_engineer_features(raw)

    train_index, test_index, diagnostics = artist_group_split(cleaned)
    train_artists = set(cleaned.loc[train_index, "artists"].str.split(";").str[0])
    test_artists = set(cleaned.loc[test_index, "artists"].str.split(";").str[0])

    assert train_artists.isdisjoint(test_artists)
    assert diagnostics["artist_overlap"] == 0
    assert len(train_index) + len(test_index) == len(cleaned)


def test_missing_raw_data_has_clear_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "dataset.csv"

    with pytest.raises(FileNotFoundError, match="Raw dataset not found"):
        load_raw_data(missing_path)


def test_module_import_does_not_require_tensorflow() -> None:
    script = f"""
import builtins
import sys

real_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == "tensorflow" or name.startswith("tensorflow."):
        raise ImportError("TensorFlow import blocked for this test")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
sys.path.insert(0, {str(PROJECT_ROOT / "src")!r})

import music_popularity_pipeline as pipeline

assert pipeline.RANDOM_STATE == 42
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_model_card_matches_committed_evaluation_artifacts() -> None:
    model_card = (PROJECT_ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    main_metrics = pd.read_csv(PROJECT_ROOT / "reports" / "model_metrics.csv")
    artist_metrics = pd.read_csv(PROJECT_ROOT / "reports" / "model_metrics_artist_holdout.csv")
    diagnostics = json.loads(
        (PROJECT_ROOT / "reports" / "artist_holdout_diagnostics.json").read_text(encoding="utf-8")
    )

    keras = main_metrics.loc[main_metrics["model"].str.startswith("Keras")].iloc[0]
    artist_logit = artist_metrics.loc[artist_metrics["model"].str.startswith("Logistic")].iloc[0]

    assert f"{keras['f1']:.3f}" in model_card
    assert f"{keras['pr_auc']:.3f}" in model_card
    assert f"{keras['roc_auc']:.3f}" in model_card
    assert f"{artist_logit['f1']:.3f}" in model_card
    assert diagnostics["artist_overlap"] == 0
    assert f"Primary-artist overlap is `{diagnostics['artist_overlap']}`" in model_card
    assert "not a future-hit forecast" in model_card
