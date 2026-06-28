"""Tests for feature-store assembly and CV split helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

import src.feature_engineering as cv_splits
import src.feature_engineering as feature_store
from src.constants import load_constants


def test_add_temporal_features_creates_lags_and_season():
    df = pd.DataFrame(
        {
            "city": ["Delhi"] * 5,
            "station_name": ["S1"] * 5,
            "date_ist": pd.date_range("2024-01-01", periods=5, freq="D"),
            "pm25": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    season_map = load_constants("configs/frozen_constants.yaml")["features"]["season_map"]
    out = feature_store.add_temporal_features(df, season_map=season_map)
    assert "season" in out.columns
    assert out["season"].iloc[0] == "winter"
    assert out["pm25_lag1"].iloc[2] == 20.0
    assert out["pm25_lag2"].iloc[3] == 20.0


def test_add_temporal_features_loads_season_map_from_config():
    df = pd.DataFrame(
        {
            "city": ["Delhi"] * 5,
            "station_name": ["S1"] * 5,
            "date_ist": pd.date_range("2024-01-01", periods=5, freq="D"),
            "pm25": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    out = feature_store.add_temporal_features(df)
    assert "season" in out.columns
    assert out["season"].iloc[0] == "winter"


def test_impute_aod_fills_missing_from_nearest_train_stations():
    df = pd.DataFrame(
        {
            "city": ["Delhi"] * 4,
            "station_name": ["S1", "S1", "S1", "S2"],
            "lat": [28.6, 28.6, 28.6, 28.61],
            "lon": [77.2, 77.2, 77.2, 77.21],
            "date_ist": pd.date_range("2024-01-01", periods=4, freq="D"),
            "aod_550_mean": [0.2, None, None, 0.4],
        }
    )
    train_mask = pd.Series([True, True, False, False], index=df.index)
    out = feature_store.impute_aod(df, train_mask=train_mask)
    assert out["aod_550_mean"].isna().sum() == 0
    assert out["aod_550_mean_imputed"].sum() == 2
    # Both missing rows belong to S1; the nearest training station is S1 itself.
    assert np.isclose(out.loc[out["aod_550_mean_imputed"], "aod_550_mean"].iloc[0], 0.2)


def test_impute_aod_uses_only_train_rows_for_statistics():
    """A held-out test row must not influence the value imputed for a train row."""
    df = pd.DataFrame(
        {
            "city": ["Delhi"] * 3,
            "station_name": ["S1", "S2", "S1"],
            "lat": [28.6, 28.61, 28.6],
            "lon": [77.2, 77.21, 77.2],
            "date_ist": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            "aod_550_mean": [None, 0.8, 0.6],
        }
    )
    train_mask = pd.Series([True, False, True], index=df.index)
    out = feature_store.impute_aod(df, train_mask=train_mask)
    # Row 0 (train) can only see row 2 (train) because row 1 is held-out.
    assert out.loc[0, "aod_550_mean"] == out.loc[2, "aod_550_mean"]


def test_hash_station_fold_is_deterministic():
    df = pd.DataFrame({"station_name": ["S1", "S2", "S3", "S1"]})
    out = cv_splits.hash_station_fold(df, n_folds=3, seed=42)
    assert out["station_fold"].nunique() <= 3
    assert out.loc[out["station_name"] == "S1", "station_fold"].nunique() == 1


def test_mark_test_blocks_respects_temporal_order():
    df = pd.DataFrame(
        {
            "station_name": ["S1"] * 60,
            "date_ist": pd.date_range("2024-01-01", periods=60, freq="D"),
        }
    )
    out = cv_splits.mark_test_blocks(df, test_block_weeks=2, embargo_weeks=1)
    splits = out.set_index("date_ist")["split"]
    assert splits.iloc[-1] == "test"
    assert splits.iloc[-14] == "test"
    assert splits.iloc[-21] == "embargo"
    assert splits.iloc[0] == "train"


def test_mark_test_blocks_preserves_station_name_column():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    # Interleaved station order: S1, S2, S1, S2, ...
    df = pd.DataFrame(
        {
            "station_name": ["S1", "S2"] * 30,
            "date_ist": dates.repeat(2),
        }
    )
    out = cv_splits.mark_test_blocks(df)
    assert "station_name" in out.columns
    assert out["station_name"].tolist() == df["station_name"].tolist()
    # Each row should keep its original station identity.
    assert (out["station_name"] == df["station_name"]).all()


def test_impute_aod_handles_per_city_station_indices():
    """Regression test: multi-city inputs where global station_idx != city positional index.

    The first city consumes global indices 0 and 1, so the second city's stations
    start at global index 2. The per-city distance matrix is only 2x2; using the
    global index would raise an IndexError.
    """
    df = pd.DataFrame(
        {
            "city": ["CityA"] * 2 + ["CityB"] * 2,
            "station_name": ["A1", "A2", "B1", "B2"],
            "lat": [10.0, 10.01, 20.0, 20.01],
            "lon": [10.0, 10.01, 20.0, 20.01],
            "date_ist": pd.to_datetime(["2024-01-01"] * 4),
            "aod_550_mean": [0.4, None, 0.8, None],
        }
    )
    out = feature_store.impute_aod(df)
    assert out["aod_550_mean"].isna().sum() == 0
    assert out["aod_550_mean_imputed"].sum() == 2
    # Each missing row should borrow from its nearest same-city neighbour.
    assert np.isclose(out.loc[1, "aod_550_mean"], 0.4)
    assert np.isclose(out.loc[3, "aod_550_mean"], 0.8)
