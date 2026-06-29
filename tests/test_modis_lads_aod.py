"""Tests for the free NASA LAADS MODIS MCD19A2 AOD ingestion module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.modis_lads_aod import (
    _download_lads_file,
    _extract_mcd19a2_buffer,
    _list_lads_files,
    latlon_to_modis_tile,
    modis_aod_at_points,
)


@pytest.mark.parametrize(
    "lat,lon,expected_h,expected_v",
    [
        (28.65, 77.10, 24, 6),   # Delhi
        (19.10, 72.925, 24, 7),  # Mumbai
        (18.55, 73.875, 25, 7),  # Pune
    ],
)
def test_latlon_to_modis_tile(lat, lon, expected_h, expected_v):
    h, v = latlon_to_modis_tile(lat, lon)
    assert h == expected_h
    assert v == expected_v


def test_list_lads_files_parses_json_content():
    fake_json = {
        "content": [
            {"name": "MCD19A2.A2024001.h24v06.061.2024001000000.hdf", "size": 1_000_000},
            {"name": "MCD19A2.A2024001.h24v07.061.2024001000000.hdf", "size": 1_000_000},
            {"name": "README.txt", "size": 100},
        ]
    }

    with patch("src.modis_lads_aod.requests.Session.get") as mock_get:
        mock_get.return_value.raise_for_status = lambda: None
        mock_get.return_value.json = lambda: fake_json
        files = _list_lads_files(2024, 1, 24, 6, token="fake-token")

    assert files == ["MCD19A2.A2024001.h24v06.061.2024001000000.hdf"]


def test_download_lads_file_caches_and_uses_token(tmp_path):
    filename = "MCD19A2.A2024001.h24v06.061.2024001000000.hdf"

    class FakeResponse:
        status_code = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            return [b"fake-hdf-bytes"]

    with patch("src.modis_lads_aod.requests.get", return_value=FakeResponse()) as mock_get:
        path = _download_lads_file(
            filename, 2024, 1, token="fake-token", cache_dir=tmp_path
        )

    assert path.exists()
    assert path.read_bytes() == b"fake-hdf-bytes"
    mock_get.assert_called_once()
    assert "Authorization" in mock_get.call_args.kwargs["headers"]


def test_extract_mcd19a2_buffer_computes_mean_std_count(monkeypatch):
    """Buffer stats should average valid AOD pixels inside the radius."""
    aod = np.full((1, 10, 10), np.nan)
    aod[0, 4:7, 4:7] = 0.5
    qa = np.zeros((1, 10, 10), dtype=np.uint16)

    def _fake_read(path, sds_name="Optical_Depth_055"):
        if sds_name == "Optical_Depth_055":
            return aod, None
        return qa, None

    def _fake_geo(hdf):
        x = np.linspace(-5000, 5000, 10)
        y = np.linspace(5000, -5000, 10)
        return np.meshgrid(x, y)

    monkeypatch.setattr("src.modis_lads_aod._read_mcd19a2_sds", _fake_read)
    monkeypatch.setattr("src.modis_lads_aod._tile_sinusoidal_grids", _fake_geo)

    stats = _extract_mcd19a2_buffer(Path("fake.hdf"), lat=0.0, lon=0.0, radius_m=3000)
    assert stats["count"] == 9
    np.testing.assert_allclose(stats["mean"], 0.5)
    np.testing.assert_allclose(stats["std"], 0.0)


def test_modis_aod_at_points_falls_back_to_openmeteo_without_token(monkeypatch):
    points = pd.DataFrame({"point_id": ["p1"], "lat": [28.65], "lon": [77.10]})
    fallback_called = {"args": None}

    def fake_daily_aod_at_points(pts, start, end, **kwargs):
        fallback_called["args"] = (pts, start, end)
        return pd.DataFrame({
            "date_ist": [pd.to_datetime("2024-01-01").date()],
            "aod_550_mean": [0.3],
            "aod_550_count": [1],
            "point_id": ["p1"],
            "lat": [28.65],
            "lon": [77.10],
        })

    monkeypatch.setattr(
        "src.satellite_meteo.daily_aod_at_points", fake_daily_aod_at_points
    )
    df = modis_aod_at_points(points, "2024-01-01", "2024-01-01")

    assert fallback_called["args"] is not None
    assert "aod_550_mean" in df.columns
