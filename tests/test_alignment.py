"""Tests for feature-store assembly and CV split helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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
    train_mask = pd.Series([True, False, True, False], index=df.index)
    out = feature_store.impute_aod(df, train_mask=train_mask)
    assert out["aod_550_mean"].isna().sum() == 0
    assert out["aod_550_mean_imputed"].sum() == 2
    # Each missing row should borrow from its nearest same-city neighbour.
    assert np.isclose(out.loc[1, "aod_550_mean"], 0.4)
    assert np.isclose(out.loc[3, "aod_550_mean"], 0.8)


def test_impute_aod_requires_train_mask():
    """Passing train_mask=None must raise to prevent silent leakage."""
    df = pd.DataFrame(
        {
            "city": ["Delhi"],
            "station_name": ["S1"],
            "lat": [28.6],
            "lon": [77.2],
            "date_ist": pd.to_datetime(["2024-01-01"]),
            "aod_550_mean": [0.2],
        }
    )
    with pytest.raises(ValueError):
        feature_store.impute_aod(df)


def test_impute_aod_excludes_held_out_station_from_neighbour_set():
    """A held-out station physically closer than any train station must not be used.

    This is the fail-loud leakage guard required by the thesis protocol.
    """
    df = pd.DataFrame(
        {
            "city": ["Delhi"] * 3,
            "station_name": ["S_train", "S_test", "S_train2"],
            "lat": [28.60, 28.6001, 28.61],
            "lon": [77.20, 77.20, 77.21],
            "date_ist": pd.to_datetime(["2024-01-01"] * 3),
            "aod_550_mean": [0.5, 0.99, 0.6],
        }
    )
    # S_test is closer to S_train than S_train2 is, but S_test is held out.
    train_mask = pd.Series([True, False, True], index=df.index)
    out = feature_store.impute_aod(df, train_mask=train_mask, spatial_k=1)
    # S_test's value (0.99) must not leak into the imputed train station.
    assert out.loc[0, "aod_550_mean"] != pytest.approx(0.99, abs=1e-6)
    assert out.loc[2, "aod_550_mean"] != pytest.approx(0.99, abs=1e-6)


def test_aod_rh_pbl_adj_feature_is_created():
    """The physics feature aod_rh_pbl_adj must be present after merge."""
    pm25 = pd.DataFrame(
        {
            "city": ["Delhi"],
            "station_name": ["S1"],
            "date_ist": [pd.to_datetime("2024-01-01").date()],
            "pm25": [100.0],
        }
    )
    weather = pd.DataFrame(
        {
            "point_id": ["S1"],
            "date_ist": [pd.to_datetime("2024-01-01").date()],
            "t2m_mean": [300.0],
            "rh_mean": [50.0],
            "blh_mean": [400.0],
            "ws10_mean": [2.0],
            "tp_sum": [0.0],
        }
    )
    aod = pd.DataFrame(
        {
            "point_id": ["S1"],
            "date_ist": [pd.to_datetime("2024-01-01").date()],
            "aod_550_mean": [1.0],
            "aod_550_count": [1],
        }
    )
    static = pd.DataFrame(
        {
            "city": ["Delhi"],
            "point_id": ["S1"],
            "lat": [28.6],
            "lon": [77.2],
            "built_up_m2": [1000.0],
        }
    )
    df = feature_store.merge_features(pm25, weather, aod, static)
    assert "aod_rh_pbl_adj" in df.columns
    assert "aod_missing" in df.columns
    expected = 1.0 * (1.0 / (1.0 - 0.5)) ** 0.6 / (400.0 + 100.0)
    assert df["aod_rh_pbl_adj"].iloc[0] == pytest.approx(expected, rel=1e-5)


def test_build_nested_cv_split_holds_out_whole_stations():
    """Test-fold stations must be entirely test or embargo; train stations must not be test."""
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    df = pd.DataFrame(
        {
            "station_name": ["S1"] * 90 + ["S2"] * 90 + ["S3"] * 90,
            "date_ist": list(dates) * 3,
        }
    )
    # Pre-compute deterministic folds so we can pick real test/calibration folds.
    df = cv_splits.hash_station_fold(df, n_folds=3)
    folds = df[["station_name", "station_fold"]].drop_duplicates().set_index("station_name")["station_fold"]
    test_fold = int(folds.iloc[0])
    cal_fold = int(folds[folds != test_fold].iloc[0])

    out = cv_splits.build_nested_cv_split(
        df, n_folds=3, test_fold=test_fold, calibration_fold=cal_fold
    )
    assert "station_fold" in out.columns

    test_stations = set(out.loc[out["split"] == "test", "station_name"])
    train_stations = set(out.loc[out["split"] == "train", "station_name"])
    cal_stations = set(out.loc[out["split"] == "calibration", "station_name"])

    assert len(test_stations) >= 1
    assert len(cal_stations) >= 1
    assert test_stations.isdisjoint(train_stations)
    assert test_stations.isdisjoint(cal_stations)
    assert cal_stations.isdisjoint(train_stations)


def test_build_nested_cv_split_has_multiple_test_blocks():
    """With a long series there should be multiple test blocks per station."""
    dates = pd.date_range("2024-01-01", periods=120, freq="D")
    df = pd.DataFrame(
        {
            "station_name": ["S1"] * 120,
            "date_ist": dates,
        }
    )
    out = cv_splits.build_nested_cv_split(df, n_folds=2, test_fold=0)
    test_dates = out.loc[out["split"] == "test", "date_ist"]
    # At least two separate 4-week blocks should exist.
    assert len(test_dates) >= 56
    # Embargo rows must exist on both sides of test blocks.
    assert (out["split"] == "embargo").sum() > 0


def test_assign_station_split_marks_test_and_calibration_disjoint():
    df = pd.DataFrame(
        {
            "station_name": ["S1", "S1", "S2", "S2", "S3", "S3"],
            "station_fold": [0, 0, 1, 1, 2, 2],
        }
    )
    out = cv_splits.assign_station_split(df, test_fold=0, calibration_fold=1)
    assert set(out[out["station_name"] == "S1"]["station_split"]) == {"test"}
    assert set(out[out["station_name"] == "S2"]["station_split"]) == {"calibration"}
    assert set(out[out["station_name"] == "S3"]["station_split"]) == {"train"}


def test_mask_pm25_lags_for_held_out_nodes():
    df = pd.DataFrame(
        {
            "station_name": ["S1", "S1", "S1", "S2", "S2", "S2"],
            "split": ["train", "train", "test", "train", "test", "calibration"],
            "pm25_lag1": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "pm25_roll7_mean": [11.0, 21.0, 31.0, 41.0, 51.0, 61.0],
        }
    )
    out = feature_store.mask_pm25_lags_for_held_out_nodes(df)
    assert out.loc[out["split"] == "train", "pm25_lag1"].notna().all()
    assert out.loc[out["split"] != "train", "pm25_lag1"].isna().all()
    assert out.loc[out["split"] != "train", "pm25_roll7_mean"].isna().all()
