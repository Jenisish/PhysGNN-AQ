"""Tests for baseline feature-engineering helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.baseline_features import (
    CityAverageTransformer,
    add_city_averages,
    add_lagged_features,
    drop_target_leakage_features,
    engineer_features,
)


def test_drop_target_leakage_features_removes_all_pm25_lag_roll():
    df = pd.DataFrame(
        {
            "pm25": [10.0, 20.0, 30.0],
            "pm25_lag1": [9.0, 19.0, 29.0],
            "pm25_lag2": [8.0, 18.0, 28.0],
            "pm25_lag3": [7.0, 17.0, 27.0],
            "pm25_roll7_mean": [10.5, 20.5, 30.5],
            "pm25_other": [11.0, 21.0, 31.0],
            "aod_550_mean": [0.5, 0.6, 0.7],
        }
    )
    out, dropped = drop_target_leakage_features(df)
    assert sorted(dropped) == sorted(
        ["pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_roll7_mean"]
    )
    assert "pm25" in out.columns
    assert "aod_550_mean" in out.columns
    assert "pm25_other" in out.columns
    assert not any(c.startswith(("pm25_lag", "pm25_roll")) for c in out.columns)



def _make_base_df(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "city": ["Delhi"] * (n // 2) + ["Mumbai"] * (n - n // 2),
            "station_name": ["S1"] * (n // 4) + ["S2"] * (n // 4) + ["S3"] * (n // 4) + ["S4"] * (n - 3 * (n // 4)),
            "date_ist": pd.date_range("2024-01-01", periods=n, freq="D"),
            "built_up_m2": rng.uniform(1e3, 1e6, n),
            "aod_550_mean": rng.uniform(0, 1.5, n),
            "rh_mean": rng.uniform(20, 90, n),
            "t2m_mean": rng.uniform(15, 40, n),
            "ws10_mean": rng.uniform(0, 10, n),
            "tp_sum": rng.exponential(5, n),
            "blh_mean": rng.uniform(100, 2000, n),
            "sp_mean": rng.uniform(990, 1020, n),
            "d2m_mean": rng.uniform(10, 25, n),
            "lat": rng.uniform(18.5, 28.7, n),
            "lon": rng.uniform(72.8, 77.3, n),
            "month": np.repeat([1, 2], n // 2),
            "weekofyear": np.repeat([1, 2], n // 2),
            "year": np.repeat([2024, 2025], n // 2),
            "pm25": rng.uniform(5, 200, n),
        }
    )


def test_engineer_features_preserves_row_count_and_does_not_leak():
    df = _make_base_df()
    out = engineer_features(df)

    assert len(out) == len(df)
    pm_derived = [c for c in out.columns if c.startswith(("pm25_lag", "pm25_roll"))]
    assert not pm_derived, f"Unexpected PM2.5-derived columns: {pm_derived}"

    expected = [
        "log_built_up",
        "log_aod",
        "aod_x_rh",
        "aod_x_t2m",
        "ws_x_rh",
        "tp_x_rh",
        "blh_x_ws",
        "month_sin",
        "month_cos",
        "week_sin",
        "week_cos",
        "dist_to_city_center_km",
        "city_month",
        "city_year",
    ]
    for col in expected:
        assert col in out.columns


def test_engineer_features_raises_on_missing_required_columns():
    df = pd.DataFrame({"aod_550_mean": [1, 2]})
    with pytest.raises(KeyError):
        engineer_features(df)


def test_add_city_averages_uses_train_only():
    train = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Mumbai"],
            "date_ist": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01"]),
            "aod_550_mean": [1.0, 3.0, 5.0],
        }
    )
    test = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Pune"],
            "date_ist": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]),
            "aod_550_mean": [100.0, 100.0, 100.0],
        }
    )

    train_aug, test_aug = add_city_averages(train, test, ["aod_550_mean"])

    # Train average should be (1+3)/2 = 2, never influenced by test 100.0
    assert train_aug["city_avg_aod_550_mean"].iloc[0] == pytest.approx(2.0)
    assert test_aug["city_avg_aod_550_mean"].iloc[0] == pytest.approx(2.0)

    # Unseen city/date combo must stay NaN (left join)
    assert pd.isna(test_aug["city_avg_aod_550_mean"].iloc[1])
    assert pd.isna(test_aug["city_avg_aod_550_mean"].iloc[2])


def test_city_average_transformer_adds_expected_columns():
    train = _make_base_df(n=40)
    test = _make_base_df(n=20, seed=1)

    cols = ["aod_550_mean", "rh_mean"]
    tr = CityAverageTransformer(cols=cols)
    tr.fit(train)
    out = tr.transform(test)

    assert "city_avg_aod_550_mean" in out.columns
    assert "city_avg_rh_mean" in out.columns
    assert len(out) == len(test)


def test_city_average_transformer_matches_train_only_averages():
    train = pd.DataFrame(
        {
            "city": ["Delhi"] * 3 + ["Mumbai"] * 2,
            "date_ist": pd.to_datetime(
                ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-01", "2024-01-01"]
            ),
            "aod_550_mean": [1.0, 3.0, 4.0, 5.0, 7.0],
            "rh_mean": [10.0, 30.0, 40.0, 50.0, 70.0],
        }
    )
    test = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Pune"],
            "date_ist": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-01"]),
            "aod_550_mean": [999.0, 999.0, 999.0],
            "rh_mean": [999.0, 999.0, 999.0],
        }
    )

    tr = CityAverageTransformer(cols=["aod_550_mean", "rh_mean"])
    tr.fit(train)
    out = tr.transform(test)

    # Known combo gets train-only average
    assert out.loc[0, "city_avg_aod_550_mean"] == pytest.approx(2.0)
    assert out.loc[0, "city_avg_rh_mean"] == pytest.approx(20.0)

    # Unknown combos get global mean imputation
    global_aod = train["aod_550_mean"].mean()
    global_rh = train["rh_mean"].mean()
    assert out.loc[1, "city_avg_aod_550_mean"] == pytest.approx(global_aod)
    assert out.loc[2, "city_avg_rh_mean"] == pytest.approx(global_rh)


def test_city_average_transformer_does_not_store_full_training_dataframe():
    train = _make_base_df(n=50)
    tr = CityAverageTransformer(cols=["aod_550_mean"])
    tr.fit(train)

    assert not hasattr(tr, "train_df_")
    assert hasattr(tr, "avgs_")
    assert set(tr.avgs_.columns) == {"city", "date_ist", "city_avg_aod_550_mean"}


def test_city_average_transformer_get_feature_names_out():
    tr = CityAverageTransformer(cols=["aod_550_mean"])
    tr.fit(_make_base_df(n=10))
    names = tr.get_feature_names_out(["city", "aod_550_mean"])
    assert list(names) == ["city", "aod_550_mean", "city_avg_aod_550_mean"]


def test_city_average_transformer_is_sklearn_cloneable():
    from sklearn.base import clone

    tr = CityAverageTransformer(cols=["aod_550_mean"], keys=("city", "date_ist"))
    cloned = clone(tr)
    assert cloned.cols == tr.cols
    assert cloned.keys == tr.keys
    assert not hasattr(cloned, "avgs_")


def test_city_average_transformer_adds_anomalies():
    train = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Mumbai"],
            "date_ist": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01"]),
            "aod_550_mean": [1.0, 3.0, 5.0],
        }
    )
    test = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi"],
            "date_ist": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "aod_550_mean": [2.5, 2.5],
        }
    )

    tr = CityAverageTransformer(cols=["aod_550_mean"], anomaly_cols=["aod_550_mean"])
    tr.fit(train)
    out = tr.transform(test)

    # Train avg for Delhi = 2.0; anomaly = 2.5 - 2.0 = 0.5
    assert out["city_avg_aod_550_mean"].iloc[0] == pytest.approx(2.0)
    assert out["city_anom_aod_550_mean"].iloc[0] == pytest.approx(0.5)
    # Unseen date uses global mean for avg, anomaly = value - global_mean
    global_mean = train["aod_550_mean"].mean()
    assert out["city_anom_aod_550_mean"].iloc[1] == pytest.approx(2.5 - global_mean)


def test_city_average_transformer_works_with_monthly_keys():
    train = _make_base_df(n=40)
    test = _make_base_df(n=20, seed=1)

    tr = CityAverageTransformer(cols=["aod_550_mean"], keys=["city", "month"])
    tr.fit(train)
    out = tr.transform(test)

    assert "city_avg_aod_550_mean" in out.columns
    assert len(out) == len(test)


def test_city_average_transformer_custom_prefix():
    train = _make_base_df(n=20)
    test = _make_base_df(n=10, seed=2)

    tr = CityAverageTransformer(
        cols=["aod_550_mean"], keys=["city", "month"], prefix="city_month_avg"
    )
    tr.fit(train)
    out = tr.transform(test)

    assert "city_month_avg_aod_550_mean" in out.columns
    assert "city_avg_aod_550_mean" not in out.columns


def test_city_average_transformer_custom_prefix_is_cloneable():
    from sklearn.base import clone

    tr = CityAverageTransformer(
        cols=["aod_550_mean"], keys=("city", "month"), prefix="city_month_avg"
    )
    cloned = clone(tr)
    assert cloned.prefix == tr.prefix


def test_add_lagged_features_creates_per_station_lags():
    df = pd.DataFrame(
        {
            "station_name": ["S1", "S1", "S1", "S2", "S2", "S2"],
            "date_ist": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"] * 2
            ),
            "aod_550_mean": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    out = add_lagged_features(df, ["aod_550_mean"], lags=[1, 2])
    assert "aod_550_mean_lag1" in out.columns
    assert "aod_550_mean_lag2" in out.columns

    # After sorting by station/date, lag1 for S1 is [nan, 1, 2] and for S2 is [nan, 10, 20]
    s1 = out[out["station_name"] == "S1"].sort_values("date_ist")
    s2 = out[out["station_name"] == "S2"].sort_values("date_ist")
    assert s1["aod_550_mean_lag1"].tolist()[1:] == [1.0, 2.0]
    assert s1["aod_550_mean_lag2"].tolist()[2:] == [1.0]
    assert s2["aod_550_mean_lag1"].tolist()[1:] == [10.0, 20.0]
    assert s2["aod_550_mean_lag2"].tolist()[2:] == [10.0]
    assert pd.isna(s1["aod_550_mean_lag1"].iloc[0])
    assert pd.isna(s2["aod_550_mean_lag1"].iloc[0])


def test_add_lagged_features_raises_on_missing_columns():
    df = pd.DataFrame({"station_name": ["S1"], "date_ist": pd.to_datetime(["2024-01-01"])})
    with pytest.raises(KeyError):
        add_lagged_features(df, ["aod_550_mean"])
