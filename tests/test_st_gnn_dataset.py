"""Tests for the ST-GNN daily snapshot dataset."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from src.st_gnn_data import build_graph
from src.st_gnn_data import STGNNDataset


def _make_feature_df(n_nodes: int = 4, n_dates: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stations = [f"S{i}" for i in range(n_nodes)]
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")

    rows = []
    for date in dates:
        for station in stations:
            split = "test" if station == "S0" and date.day % 2 == 0 else "train"
            rows.append(
                {
                    "city": "Delhi",
                    "station_name": station,
                    "date_ist": date,
                    "pm25": rng.uniform(5, 200) if split == "train" else np.nan,
                    "t2m_mean": rng.uniform(15, 40) if rng.random() > 0.2 else np.nan,
                    "rh_mean": rng.uniform(20, 90),
                    "aod_550_mean": rng.uniform(0, 1.5),
                    "year": 2024,
                    "month": 1,
                    "season": "winter",
                    "split": split,
                    "station_fold": 0,
                    "location_id": "L",
                    "sensor_id": "SR",
                    "location_name": "Loc",
                    "pm25_lag1": rng.uniform(5, 200),
                    "pm25_roll7_mean": rng.uniform(5, 200),
                }
            )
    return pd.DataFrame(rows)


def _make_graph(df: pd.DataFrame):
    cols = [c for c in ["station_name", "lat", "lon", "city"] if c in df.columns]
    points = df[cols].drop_duplicates(subset="station_name").reset_index(drop=True)
    return build_graph(points, k=2, max_dist_km=50.0)


@pytest.fixture
def dataset():
    df = _make_feature_df()
    # Add lat/lon explicitly.
    lat_lon = {
        "S0": (28.61, 77.21),
        "S1": (28.65, 77.32),
        "S2": (28.70, 77.18),
        "S3": (19.08, 72.88),
    }
    for station, (lat, lon) in lat_lon.items():
        df.loc[df["station_name"] == station, "lat"] = lat
        df.loc[df["station_name"] == station, "lon"] = lon

    graph = _make_graph(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "feature_matrix.parquet")
        df.to_parquet(path, index=False)
        ds = STGNNDataset(path, graph)
        yield ds, df


def test_dataset_length_equals_unique_dates(dataset):
    ds, df = dataset
    assert len(ds) == df["date_ist"].nunique()


def test_data_has_correct_nodes_and_shape(dataset):
    ds, _ = dataset
    data = ds[0]
    assert isinstance(data.x, torch.Tensor)
    assert data.x.shape[0] == ds.n_nodes
    assert data.x.shape[1] == ds.n_features
    assert data.y.shape[0] == ds.n_nodes
    assert data.train_mask.shape[0] == ds.n_nodes
    assert data.test_mask.shape[0] == ds.n_nodes


def test_train_and_test_masks_nonempty_and_disjoint(dataset):
    ds, _ = dataset
    for i in range(len(ds)):
        data = ds[i]
        assert data.train_mask.sum() > 0
        # Some days may have no test nodes by fixture construction.
        overlap = data.train_mask & data.test_mask
        assert overlap.sum() == 0


def test_imputation_uses_train_only_median():
    df = _make_feature_df(n_nodes=3, n_dates=5)
    lat_lon = {
        "S0": (28.61, 77.21),
        "S1": (28.65, 77.32),
        "S2": (28.70, 77.18),
    }
    for station, (lat, lon) in lat_lon.items():
        df.loc[df["station_name"] == station, "lat"] = lat
        df.loc[df["station_name"] == station, "lon"] = lon

    # Inject a large outlier into a test row; it must not affect imputation.
    test_idx = df[(df["station_name"] == "S0") & (df["split"] == "test")].index[0]
    df.loc[test_idx, "t2m_mean"] = 9999.0

    graph = _make_graph(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "feature_matrix.parquet")
        df.to_parquet(path, index=False)
        ds = STGNNDataset(path, graph)

    train_median = df[df["split"] == "train"]["t2m_mean"].median()
    assert ds.imputer.statistics_[ds.numeric_cols.index("t2m_mean")] == pytest.approx(
        train_median
    )


def test_pm25_derived_columns_dropped():
    df = _make_feature_df()
    lat_lon = {
        "S0": (28.61, 77.21),
        "S1": (28.65, 77.32),
        "S2": (28.70, 77.18),
        "S3": (19.08, 72.88),
    }
    for station, (lat, lon) in lat_lon.items():
        df.loc[df["station_name"] == station, "lat"] = lat
        df.loc[df["station_name"] == station, "lon"] = lon

    graph = _make_graph(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "feature_matrix.parquet")
        df.to_parquet(path, index=False)
        ds = STGNNDataset(path, graph)

    assert "pm25_lag1" not in ds.feature_names
    assert "pm25_roll7_mean" not in ds.feature_names
    assert "station_name" not in ds.feature_names


def test_encoder_fit_on_train_rows_only():
    df = _make_feature_df(n_nodes=3, n_dates=5)
    lat_lon = {
        "S0": (28.61, 77.21),
        "S1": (28.65, 77.32),
        "S2": (28.70, 77.18),
    }
    for station, (lat, lon) in lat_lon.items():
        df.loc[df["station_name"] == station, "lat"] = lat
        df.loc[df["station_name"] == station, "lon"] = lon

    test_mask = df["split"] == "test"
    df.loc[test_mask, "season"] = "summer"

    graph = _make_graph(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "feature_matrix.parquet")
        df.to_parquet(path, index=False)
        ds = STGNNDataset(path, graph)

    assert "season_summer" not in ds.encoded_feature_names
    assert "season_winter" in ds.encoded_feature_names


def test_absent_station_gets_global_train_vector():
    df = _make_feature_df(n_nodes=3, n_dates=5)
    lat_lon = {
        "S0": (28.61, 77.21),
        "S1": (28.65, 77.32),
        "S2": (28.70, 77.18),
    }
    for station, (lat, lon) in lat_lon.items():
        df.loc[df["station_name"] == station, "lat"] = lat
        df.loc[df["station_name"] == station, "lon"] = lon

    first_date = df["date_ist"].min()
    df = df[~((df["station_name"] == "S2") & (df["date_ist"] == first_date))].copy()

    graph = _make_graph(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "feature_matrix.parquet")
        df.to_parquet(path, index=False)
        ds = STGNNDataset(path, graph)

    idx = ds.dates.index(first_date)
    data = ds[idx]
    s2_id = ds.node_index["S2"]
    expected = torch.tensor(ds.global_train_feature_vector, dtype=torch.float)

    assert torch.allclose(data.x[s2_id], expected)
    assert not torch.isnan(data.x[s2_id]).any()
    assert data.missing_mask[s2_id].item()
    for station in ("S0", "S1"):
        assert not data.missing_mask[ds.node_index[station]].item()


def test_embargo_rows_are_excluded_from_snapshots():
    """Rows with split=='embargo' must be removed before building daily snapshots."""
    df = _make_feature_df(n_nodes=2, n_dates=2)
    lat_lon = {"S0": (28.61, 77.21), "S1": (28.65, 77.32)}
    for station, (lat, lon) in lat_lon.items():
        df.loc[df["station_name"] == station, "lat"] = lat
        df.loc[df["station_name"] == station, "lon"] = lon

    last_date = df["date_ist"].max()
    df.loc[df["date_ist"] == last_date, "split"] = "embargo"

    graph = _make_graph(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "feature_matrix.parquet")
        df.to_parquet(path, index=False)
        ds = STGNNDataset(path, graph)

    assert last_date not in ds.dates
    for i in range(len(ds)):
        data = ds[i]
        has_any_labelled_node = bool(
            data.train_mask.sum() + data.val_mask.sum() + data.test_mask.sum()
        )
        assert has_any_labelled_node, f"snapshot {i} has no labelled nodes"
