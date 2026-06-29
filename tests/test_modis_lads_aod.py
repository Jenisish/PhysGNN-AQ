"""Tests for the free NASA LAADS MODIS MCD19A2 AOD ingestion module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests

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


def test_list_lads_files_retries_transient_errors():
    bad_response = requests.Response()
    bad_response.status_code = 503
    good_json = {
        "content": [
            {"name": "MCD19A2.A2024001.h24v06.061.2024001000000.hdf", "size": 1},
        ]
    }
    good_response = requests.Response()
    good_response.status_code = 200
    good_response.json = lambda: good_json

    for resp in [bad_response, good_response]:
        resp.raise_for_status = lambda: None

    with patch("src.modis_lads_aod.requests.Session.get", side_effect=[bad_response, good_response]) as mock_get:
        files = _list_lads_files(2024, 1, 24, 6, token="t")

    assert len(files) == 1
    assert mock_get.call_count == 2


def test_download_lads_file_uses_existing_cache(tmp_path):
    filename = "MCD19A2.A2024001.h24v06.061.2024001000000.hdf"
    dest = tmp_path / "MCD19A2" / "61" / "2024" / "001" / filename
    dest.parent.mkdir(parents=True)
    dest.write_text("cached")

    with patch("src.modis_lads_aod.requests.get") as mock_get:
        path = _download_lads_file(filename, 2024, 1, cache_dir=tmp_path)

    assert path.read_text() == "cached"
    mock_get.assert_not_called()


def test_modis_aod_at_points_with_token_and_mocked_hdf(monkeypatch, tmp_path):
    monkeypatch.setenv("LAADS_APP_TOKEN", "fake-token")

    points = pd.DataFrame({"point_id": ["p1"], "lat": [0.0], "lon": [0.0]})

    def fake_list(year, doy, h, v, token):
        return ["MCD19A2.A2024001.h00v00.061.2024001000000.hdf"]

    def fake_download(filename, year, doy, token, cache_dir=None):
        return Path("fake.hdf")

    def fake_extract(path, lat, lon, radius_m, qa_min=0):
        return {"mean": 0.42, "std": 0.05, "count": 5, "valid_fraction": 0.8}

    monkeypatch.setattr("src.modis_lads_aod._list_lads_files", fake_list)
    monkeypatch.setattr("src.modis_lads_aod._download_lads_file", fake_download)
    monkeypatch.setattr("src.modis_lads_aod._extract_mcd19a2_buffer", fake_extract)
    monkeypatch.setattr("src.modis_lads_aod._import_pyhdf", lambda: (object, object))

    df = modis_aod_at_points(points, "2024-01-01", "2024-01-01")
    assert len(df) == 1
    assert df["aod_550_mean"].iloc[0] == 0.42
    assert df["aod_550_count"].iloc[0] == 5
