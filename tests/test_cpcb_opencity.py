"""Tests for CPCB OpenCity fuzzy matching and CSV helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion_cpcb_openaq import (
    _normalize_name,
    _site_token,
    match_station_name,
    read_cpcb_csv,
    station_csv_to_daily,
    _resource_station_name,
    fetch_package_resources,
)


# ── _normalize_name ───────────────────────────────────────────────────────

def test_normalize_name_basic():
    assert _normalize_name("ITO, Delhi") == "itodelhi"
    assert _normalize_name("Anand Vihar - CPCB") == "anandviharcpcb"


def test_normalize_name_empty():
    assert _normalize_name("") == ""
    assert _normalize_name(None) == ""


def test_normalize_name_strips_non_alphanumeric():
    assert _normalize_name("Punjabi Bagh (West)") == "punjabibaghwest"
    assert _normalize_name("R.K. Puram") == "rkpuram"


# ── _site_token ───────────────────────────────────────────────────────────

def test_site_token_extracts_prefix():
    assert _site_token("ITO, Delhi - CPCB") == "ito"
    assert _site_token("Anand Vihar - CPCB") == "anandvihar"


def test_site_token_no_comma_or_dash():
    assert _site_token("Shadipur") == "shadipur"


def test_site_token_empty():
    assert _site_token("") == ""
    assert _site_token(None) == ""


# ── match_station_name ────────────────────────────────────────────────────

def _make_locations() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "location_id": ["loc1", "loc2", "loc3", "loc4"],
            "station_name": [
                "ITO, Delhi - CPCB",
                "Anand Vihar, Delhi - CPCB",
                "Punjabi Bagh, Delhi - CPCB",
                "Shadipur, Delhi - CPCB",
            ],
            "lat": [28.6, 28.7, 28.8, 28.9],
            "lon": [77.2, 77.3, 77.4, 77.5],
        }
    )
    df["station_name_norm"] = df["station_name"].apply(_normalize_name)
    return df


def test_match_by_site_token():
    """Site token exact match should win immediately."""
    locs = _make_locations()
    result = match_station_name("ITO, Delhi", locs)
    assert result is not None
    assert result["location_id"] == "loc1"
    assert result["lat"] == 28.6


def test_match_by_normalized_exact():
    """Exact normalized match when site token differs."""
    locs = _make_locations()
    result = match_station_name("Anand Vihar, Delhi - CPCB", locs)
    assert result is not None
    assert result["location_id"] == "loc2"


def test_match_by_substring():
    """Substring match (token >= 4 chars) should succeed."""
    locs = _make_locations()
    result = match_station_name("Punjabi Bagh", locs)
    assert result is not None
    assert result["location_id"] == "loc3"


def test_match_by_lcs_heuristic():
    """Longest common substring >= 8 should match."""
    locs = _make_locations()
    result = match_station_name("Shadipur Delhi", locs)
    assert result is not None
    assert result["location_id"] == "loc4"


def test_match_no_candidates():
    """Empty locations DataFrame should return None."""
    empty = pd.DataFrame(columns=["location_id", "station_name", "lat", "lon", "station_name_norm"])
    result = match_station_name("ITO, Delhi", empty)
    assert result is None


def test_match_no_name():
    """Empty/None station name should return None."""
    locs = _make_locations()
    assert match_station_name("", locs) is None
    assert match_station_name(None, locs) is None  # type: ignore[arg-type]


def test_match_fails_when_lcs_too_short():
    """When no strategy matches and LCS < 8, return None."""
    locs = _make_locations()
    result = match_station_name("XYZ", locs)
    assert result is None


def test_match_station_name_returns_dict_shape():
    """Result dict must contain expected keys."""
    locs = _make_locations()
    result = match_station_name("ITO, Delhi", locs)
    assert result is not None
    assert set(result.keys()) == {"location_id", "station_name", "lat", "lon"}


# ── read_cpcb_csv ─────────────────────────────────────────────────────────

def _make_cpcb_csv(tmp_path: Path, rows: list[dict]) -> Path:
    df = pd.DataFrame(rows)
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)
    return path


def test_read_cpcb_csv_basic(tmp_path: Path):
    rows = [
        {"Timestamp": "2024-01-01 00:00:00+00:00", "PM2.5 (µg/m³)": 45.0, "Temp": 20.0},
        {"Timestamp": "2024-01-01 00:15:00+00:00", "PM2.5 (µg/m³)": 50.0, "Temp": 21.0},
        {"Timestamp": "2024-01-01 00:30:00+00:00", "PM2.5 (µg/m³)": 55.0, "Temp": 22.0},
    ]
    path = _make_cpcb_csv(tmp_path, rows)
    hourly = read_cpcb_csv(path)
    assert "datetime_utc" in hourly.columns
    assert "pm25" in hourly.columns
    assert len(hourly) == 1  # resampled to 1 hour


def test_read_cpcb_csv_missing_timestamp_col(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"PM2.5": [42.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Timestamp column"):
        read_cpcb_csv(path)


# ── station_csv_to_daily ──────────────────────────────────────────────────

def test_station_csv_to_daily_produces_both_frames(tmp_path: Path):
    # Need at least LABEL_DAILY_VALID_MIN_HOURS (18) rows for daily to be non-empty
    rows = []
    for h in range(20):
        rows.append({"Timestamp": f"2024-01-01 {h:02d}:00:00+00:00", "PM2.5 (µg/m³)": 45.0 + h})
    path = _make_cpcb_csv(tmp_path, rows)
    coords = {"location_id": "loc1", "station_name": "Test", "lat": 28.6, "lon": 77.2}
    hourly, daily = station_csv_to_daily(path, "Test", "Delhi", coords)
    assert len(hourly) == 20
    assert hourly["city"].iloc[0] == "Delhi"
    assert hourly["lat"].iloc[0] == 28.6
    assert len(daily) == 1
    assert daily["pm25"].iloc[0] == pytest.approx(54.0, abs=1e-6)


def test_station_csv_to_daily_no_coords():
    """When coords is None, location_id should fallback to station_name."""
    rows = [
        {"Timestamp": "2024-01-01 00:00:00+00:00", "PM2.5 (µg/m³)": 45.0},
    ]
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        path = _make_cpcb_csv(tmp_path, rows)
        hourly, daily = station_csv_to_daily(path, "Test", "Delhi", None)
        assert hourly["location_id"].iloc[0] == "Test"
        assert "lat" not in hourly.columns


# ── _resource_station_name ─────────────────────────────────────────────────

def test_resource_station_name_strips_suffixes():
    assert _resource_station_name("ITO 15 minute AQI Data") == "ITO"
    assert _resource_station_name("Anand Vihar AQI Data 2024") == "Anand Vihar"
    assert _resource_station_name("Shadipur") == "Shadipur"


# ── fetch_package_resources ─────────────────────────────────────────────────

def test_fetch_package_resources_raises_on_bad_status(monkeypatch):
    import requests

    class FakeResponse:
        status_code = 404
        def raise_for_status(self):
            raise requests.HTTPError("404")
        def json(self):
            return {}

    monkeypatch.setattr("src.ingestion_cpcb_openaq.requests.get", lambda *a, **kw: FakeResponse())
    with pytest.raises(requests.HTTPError):
        fetch_package_resources("https://ckan.example.com", "delhi-aq")
