"""Tests for ERA5 ingestion helpers with mocked NetCDF data."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from src.satellite_meteo import (
    _compute_rh,
    era5_to_dataframe,
    MEAN_VARIABLES,
    SUM_VARIABLES,
)


def _make_dummy_dataset(
    variables: list[str],
    lats: np.ndarray,
    lons: np.ndarray,
    times: pd.DatetimeIndex,
    values: np.ndarray | None = None,
) -> xr.Dataset:
    """Build an in-memory xarray Dataset mimicking ERA5 daily statistics."""
    data_vars = {}
    for i, var in enumerate(variables):
        shape = (len(times), len(lats), len(lons))
        v = np.ones(shape) * (values[i] if values is not None else 300.0)
        data_vars[var] = (["valid_time", "latitude", "longitude"], v)

    return xr.Dataset(
        data_vars,
        coords={
            "valid_time": times,
            "latitude": lats,
            "longitude": lons,
        },
    )


def test_compute_rh_basic():
    """Relative humidity at dewpoint = temperature should be 100%."""
    t2m = xr.DataArray([273.15 + 20.0])
    d2m = xr.DataArray([273.15 + 20.0])
    rh = _compute_rh(t2m, d2m)
    np.testing.assert_allclose(rh.values, [100.0], rtol=1e-3)


def test_compute_rh_zero_when_dry():
    """Very low dewpoint should give low RH."""
    t2m = xr.DataArray([273.15 + 30.0])
    d2m = xr.DataArray([273.15 - 10.0])
    rh = _compute_rh(t2m, d2m)
    assert rh.values[0] < 20.0


def test_era5_to_dataframe_single_point():
    """Sample ERA5 at a single lat/lon point and return a DataFrame."""
    lats = np.array([28.6, 28.7])
    lons = np.array([77.2, 77.3])
    times = pd.date_range("2024-01-01", periods=2, freq="D")

    mean_ds = _make_dummy_dataset(list(MEAN_VARIABLES.values()), lats, lons, times)
    sum_ds = _make_dummy_dataset(list(SUM_VARIABLES.values()), lats, lons, times, values=np.array([0.005]))

    nc_paths = {"mean": [Path("fake_mean.nc")], "sum": [Path("fake_sum.nc")]}
    points = pd.DataFrame({
        "point_id": ["p1"],
        "lat": [28.65],
        "lon": [77.25],
    })

    with patch("src.satellite_meteo.xr.open_mfdataset", side_effect=[mean_ds, sum_ds]):
        df = era5_to_dataframe(nc_paths, points)

    assert not df.empty
    assert "date_utc" in df.columns
    assert "point_id" in df.columns
    assert "t2m" in df.columns
    assert "tp" in df.columns
    assert "rh" in df.columns  # derived from t2m + d2m
    assert "ws10" in df.columns  # derived from u10 + v10
    assert df["point_id"].iloc[0] == "p1"


def test_era5_to_dataframe_empty_mean_paths():
    """Empty mean paths should return an empty DataFrame."""
    nc_paths: dict[str, list[Path]] = {"mean": [], "sum": []}
    points = pd.DataFrame({"point_id": ["p1"], "lat": [28.6], "lon": [77.2]})
    df = era5_to_dataframe(nc_paths, points)
    assert df.empty


def test_era5_to_dataframe_no_sum():
    """Missing sum paths should still produce mean variables."""
    lats = np.array([28.6])
    lons = np.array([77.2])
    times = pd.date_range("2024-01-01", periods=1, freq="D")
    mean_ds = _make_dummy_dataset(list(MEAN_VARIABLES.values()), lats, lons, times)

    nc_paths = {"mean": [Path("fake_mean.nc")]}
    points = pd.DataFrame({"point_id": ["p1"], "lat": [28.6], "lon": [77.2]})

    with patch("src.satellite_meteo.xr.open_mfdataset", return_value=mean_ds):
        df = era5_to_dataframe(nc_paths, points)

    assert "t2m" in df.columns
    assert "tp" not in df.columns


def test_era5_to_dataframe_multiple_points():
    """Multiple points should yield one row per point per day."""
    lats = np.array([28.0, 29.0])
    lons = np.array([77.0, 78.0])
    times = pd.date_range("2024-01-01", periods=3, freq="D")
    mean_ds = _make_dummy_dataset(list(MEAN_VARIABLES.values()), lats, lons, times)

    nc_paths = {"mean": [Path("fake_mean.nc")]}
    points = pd.DataFrame({
        "point_id": ["a", "b"],
        "lat": [28.0, 29.0],
        "lon": [77.0, 78.0],
    })

    with patch("src.satellite_meteo.xr.open_mfdataset", return_value=mean_ds):
        df = era5_to_dataframe(nc_paths, points)

    assert len(df) == 6  # 2 points × 3 days
    assert set(df["point_id"].unique()) == {"a", "b"}
