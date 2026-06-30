"""Tests for OpenAQ v3 ingestion helpers."""

from __future__ import annotations

import pandas as pd

from src.constants import OPENAQ_PM25_SCHEMA
from src.ingestion_cpcb_openaq import (
    _convert_to_ugm3,
    _parse_found,
    apply_pm25_qc,
    detect_relocations,
    fetch_openaq_locations,
    fetch_pm25,
)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"status {self.status_code}")

    def json(self):
        return self._payload


def test_unit_enforcement_accepts_ugm3_aliases():
    for unit in ("ug/m3", "µg/m³", "µg/m3"):
        value, canonical = _convert_to_ugm3(42.0, unit)
        assert value == 42.0
        assert canonical == "ug/m3"


def test_unit_enforcement_rejects_ppm_ppb():
    for unit in ("ppm", "ppb"):
        value, canonical = _convert_to_ugm3(0.04, unit)
        assert value is None
        assert canonical == unit


def test_location_parsing_extracts_pm25_sensor(monkeypatch):
    payload = {
        "meta": {"found": 1},
        "results": [
            {
                "id": 123,
                "name": "CPCB Test",
                "timezone": "Asia/Kolkata",
                "coordinates": {"latitude": 28.6, "longitude": 77.2},
                "sensors": [
                    {"id": 10, "parameter": {"id": 2, "name": "pm25"}},
                    {"id": 11, "parameter": {"id": 5, "name": "no2"}},
                ],
            }
        ],
    }

    def fake_get(url, headers, params, **kwargs):
        return FakeResponse(payload)

    monkeypatch.setattr("src.ingestion_cpcb_openaq.requests.get", fake_get)
    df = fetch_openaq_locations(
        [76.75, 28.35, 77.45, 28.95],
        "https://api.openaq.org/v3",
        {},
        city="Delhi",
        pm25_parameter_ids=[2],
    )

    assert len(df) == 1
    assert df.loc[0, "location_id"] == "123"
    assert df.loc[0, "sensor_id"] == "10"
    assert df.loc[0, "city"] == "Delhi"


def test_fetch_pm25_uses_sensor_scoped_v3_endpoint(monkeypatch):
    seen_urls = []
    payload = {
        "meta": {"found": 1},
        "results": [
            {
                "value": 42.0,
                "parameter": {"units": "µg/m³"},
                "period": {"datetimeFrom": {"utc": "2023-01-01T00:00:00Z"}},
                "coordinates": {"latitude": 28.6, "longitude": 77.2},
            }
        ],
    }

    def fake_get(url, headers, params, **kwargs):
        seen_urls.append(url)
        return FakeResponse(payload)

    monkeypatch.setattr("src.ingestion_cpcb_openaq.requests.get", fake_get)
    df = fetch_pm25(
        "sensor-1",
        "2023-01-01",
        "2023-01-02",
        "https://api.openaq.org/v3",
        {},
        location_id="loc-1",
        city="Delhi",
    )

    assert seen_urls[0].endswith("/v3/sensors/sensor-1/hours")
    assert "/v3/measurements" not in seen_urls[0]
    assert df.loc[0, "sensor_id"] == "sensor-1"
    assert df.loc[0, "location_id"] == "loc-1"
    assert df.loc[0, "unit"] == "ug/m3"


def test_schema_rejects_bad_pm25():
    df = pd.DataFrame(
        {
            "city": ["Delhi"],
            "location_id": ["loc"],
            "sensor_id": ["sensor"],
            "datetime_utc": ["2023-01-01T00:00:00Z"],
            "lat": [28.6],
            "lon": [77.2],
            "pm25": [5000.0],
            "unit": ["ug/m3"],
        }
    )
    try:
        OPENAQ_PM25_SCHEMA.validate(df, lazy=True)
    except Exception:
        return
    raise AssertionError("schema accepted out-of-bounds PM2.5")


def test_parse_found_handles_integer_and_string():
    assert _parse_found(100) == 100
    assert _parse_found("100") == 100
    assert _parse_found(">100") is None  # unknown exact count
    assert _parse_found(">1000") is None
    assert _parse_found(None) is None
    assert _parse_found("") is None


def test_pagination_continues_when_found_is_greater_than_string(monkeypatch):
    """OpenAQ returns meta.found = '>100' when count exceeds 100."""
    calls = []
    pages = [
        {"meta": {"found": ">100"}, "results": [{"id": i} for i in range(100)]},
        {"meta": {"found": ">100"}, "results": [{"id": i} for i in range(100, 200)]},
        {"meta": {"found": 200}, "results": [{"id": i} for i in range(200, 250)]},
    ]

    def fake_get(url, headers, params, **kwargs):
        calls.append(params.get("page"))
        return FakeResponse(pages[min(len(calls) - 1, len(pages) - 1)])

    monkeypatch.setattr("src.ingestion_cpcb_openaq.requests.get", fake_get)
    from src.ingestion_cpcb_openaq import _iter_pages

    results = list(_iter_pages("https://api.openaq.org/v3/locations", {}, {}, 100))
    assert len(results) == 250
    assert calls == [1, 2, 3]


def test_apply_pm25_qc_flags_out_of_bounds():
    hourly = pd.DataFrame(
        {
            "datetime_utc": pd.date_range("2024-01-01T00:00", periods=3, freq="h", tz="UTC"),
            "date_ist": [pd.to_datetime("2024-01-01").date()] * 3,
            "pm25": [50.0, 1500.0, -5.0],
        }
    )
    out = apply_pm25_qc(hourly, bounds=(2.0, 1000.0))
    assert out["pm25_valid"].tolist() == [True, False, False]


def test_apply_pm25_qc_flags_flatline():
    hourly = pd.DataFrame(
        {
            "datetime_utc": pd.date_range("2024-01-01T00:00", periods=8, freq="h", tz="UTC"),
            "date_ist": [pd.to_datetime("2024-01-01").date()] * 8,
            "pm25": [50.0] * 8,
        }
    )
    out = apply_pm25_qc(hourly, flatline_n=6)
    assert out["pm25_qc_flatline"].any()


def test_detect_relocations_splits_station_on_jump():
    hourly = pd.DataFrame(
        {
            "datetime_utc": pd.date_range("2024-01-01T00:00", periods=4, freq="h", tz="UTC"),
            "station_name": ["S1"] * 4,
            "lat": [28.6, 28.6, 29.0, 29.0],
            "lon": [77.2, 77.2, 77.2, 77.2],
        }
    )
    out = detect_relocations(hourly, jump_km=30.0)
    assert set(out["station_name"]) == {"S1", "S1_v2"}
