"""Tests for the free Open-Meteo ingestion helpers."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import src.satellite_meteo as openmeteo


def _weather_hourly() -> pd.DataFrame:
    times = pd.date_range("2024-01-01T00:00", periods=6, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "datetime_utc": times,
            "temperature_2m": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "dew_point_2m": [5.0] * 6,
            "relative_humidity_2m": [60.0] * 6,
            "precipitation": [0.0, 0.1, 0.0, 0.0, 0.2, 0.0],
            "surface_pressure": [1000.0] * 6,
            "wind_speed_10m": [2.0] * 6,
            "wind_direction_10m": [0.0, 90.0, 180.0, 270.0, 0.0, 90.0],
            "boundary_layer_height": [500.0] * 6,
        }
    )


def _aod_hourly() -> pd.DataFrame:
    times = pd.date_range("2024-01-01T00:00", periods=6, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "datetime_utc": times,
            "aerosol_optical_depth": [0.2, np.nan, 0.3, 0.4, 0.5, 0.6],
        }
    )


def test_aggregate_weather_uses_ist_date():
    daily = openmeteo._aggregate_weather(_weather_hourly())
    assert len(daily) == 1
    assert daily["date_ist"].iloc[0] == pd.to_datetime("2024-01-01").date()
    assert daily["t2m_mean"].iloc[0] == 12.5
    assert daily["t2m_min"].iloc[0] == 10.0
    assert daily["t2m_max"].iloc[0] == 15.0
    assert abs(daily["tp_sum"].iloc[0] - 0.3) < 1e-9
    assert daily["blh_mean"].iloc[0] == 500.0


def test_aggregate_weather_computes_overpass_variables():
    """Overpass columns must reflect local 10:00–14:00 averages."""
    hourly = _weather_hourly()
    # Shift timestamps so 10:00–14:00 IST falls in the UTC window.
    hourly["datetime_utc"] = pd.date_range(
        "2024-01-01T04:00", periods=6, freq="h", tz="UTC"
    )
    daily = openmeteo._aggregate_weather(hourly)
    assert "rh_overpass" in daily.columns
    assert "blh_overpass" in daily.columns
    assert daily["rh_overpass"].iloc[0] == 60.0
    assert daily["blh_overpass"].iloc[0] == 500.0


def test_aggregate_aod_uses_ist_date_and_handles_nan():
    daily = openmeteo._aggregate_aod(_aod_hourly())
    assert len(daily) == 1
    assert daily["date_ist"].iloc[0] == pd.to_datetime("2024-01-01").date()
    np.testing.assert_allclose(daily["aod_550_mean"].iloc[0], np.nanmean([0.2, 0.3, 0.4, 0.5, 0.6]))


def test_daily_weather_at_points_assigns_metadata(monkeypatch):
    def _fake_fetch(url, params, points):
        for _, row in points.iterrows():
            yield row, _weather_hourly()

    monkeypatch.setattr(openmeteo, "_fetch_batch", _fake_fetch)
    points = pd.DataFrame({"point_id": ["p1"], "lat": [1.0], "lon": [2.0]})
    df = openmeteo.daily_weather_at_points(points, "2024-01-01", "2024-01-01", batch_size=1, sleep_s=0)
    assert df["point_id"].iloc[0] == "p1"
    assert df["lat"].iloc[0] == 1.0
    assert df["lon"].iloc[0] == 2.0


def _mock_response(status_code: int, body: dict | None = None, headers: dict | None = None):
    return SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        json=lambda: body or {},
        text=str(body or ""),
    )


def test_response_is_rate_limit_detects_status_and_body():
    assert openmeteo._response_is_rate_limit(_mock_response(429))
    assert openmeteo._response_is_rate_limit(
        _mock_response(400, {"reason": "API rate limit exceeded"})
    )
    assert not openmeteo._response_is_rate_limit(_mock_response(400, {"reason": "bad request"}))
    assert not openmeteo._response_is_rate_limit(_mock_response(200))


def test_rate_limit_sleep_prefers_retry_after():
    assert openmeteo._rate_limit_sleep({"Retry-After": "45"}, 2, 10, 300) == 45.0
    assert openmeteo._rate_limit_sleep({"Retry-After": "400"}, 0, 10, 300) == 300.0


def test_rate_limit_sleep_uses_exponential_backoff_with_jitter():
    openmeteo._RNG.seed(0)
    sleep = openmeteo._rate_limit_sleep({}, 0, 10, 300)
    assert 10 <= sleep < 11

    sleep = openmeteo._rate_limit_sleep({}, 3, 10, 300)
    assert 80 <= sleep < 81


class _FakeSession:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = 0

    def get(self, url, params=None):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _fake_weather_response():
    class FakeHourly:
        def Time(self):
            return int(pd.Timestamp("2024-01-01T00:00", tz="UTC").timestamp())

        def TimeEnd(self):
            return int(pd.Timestamp("2024-01-01T06:00", tz="UTC").timestamp())

        def Interval(self):
            return 3600

        def Variables(self, i):
            return SimpleNamespace(ValuesAsNumpy=lambda: np.array([1.0] * 6))

    class FakeResponse:
        def Hourly(self):
            return FakeHourly()

    return FakeResponse()


def _patch_client_and_process(monkeypatch, outcomes):
    import importlib

    client_module = importlib.import_module("openmeteo_requests.Client")
    fake_session = _FakeSession(outcomes)
    monkeypatch.setattr(
        openmeteo, "_client", lambda: SimpleNamespace(_session=fake_session)
    )
    monkeypatch.setattr(
        client_module,
        "_process_response",
        lambda response, handler: _fake_weather_response(),
    )
    return fake_session


def test_fetch_batch_retries_429_then_succeeds(monkeypatch):
    responses = [
        SimpleNamespace(
            status_code=429, headers={"Retry-After": "5"}, json=lambda: {}, text=""
        ),
        SimpleNamespace(status_code=429, headers={}, json=lambda: {}, text=""),
        SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {},
            text="",
            raise_for_status=lambda: None,
        ),
    ]
    fake_session = _patch_client_and_process(monkeypatch, responses)

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    points = pd.DataFrame({"lat": [1.0], "lon": [2.0]})
    result = openmeteo._fetch_batch(
        openmeteo.ARCHIVE_URL, {"hourly": ["temperature_2m"]}, points
    )

    assert fake_session.calls == 3
    assert len(result) == 1
    assert len(sleeps) == 2
    assert sleeps[0] == 5.0
    assert 20 <= sleeps[1] < 21


def test_fetch_batch_retries_exception_rate_limit_then_succeeds(monkeypatch):
    class RateLimitError(Exception):
        def __init__(self, msg, headers=None):
            super().__init__(msg)
            self.headers = headers or {}

    outcomes = [
        RateLimitError("API rate limit exceeded", {"Retry-After": "7"}),
        RateLimitError("API rate limit exceeded", {}),
        SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {},
            text="",
            raise_for_status=lambda: None,
        ),
    ]
    fake_session = _patch_client_and_process(monkeypatch, outcomes)

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    points = pd.DataFrame({"lat": [1.0], "lon": [2.0]})
    result = openmeteo._fetch_batch(
        openmeteo.ARCHIVE_URL, {"hourly": ["temperature_2m"]}, points
    )

    assert fake_session.calls == 3
    assert len(result) == 1
    assert len(sleeps) == 2
    assert sleeps[0] == 7.0
    assert 20 <= sleeps[1] < 21


def test_fetch_batch_raises_after_max_rate_limits(monkeypatch):
    import openmeteo_requests

    responses = [
        SimpleNamespace(
            status_code=429, headers={"Retry-After": "1"}, json=lambda: {}, text=""
        )
        for _ in range(5)
    ]
    fake_session = _patch_client_and_process(monkeypatch, responses)

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    points = pd.DataFrame({"lat": [1.0], "lon": [2.0]})
    with pytest.raises(openmeteo_requests.OpenMeteoRequestsError):
        openmeteo._fetch_batch(
            openmeteo.ARCHIVE_URL, {"hourly": ["temperature_2m"]}, points
        )

    assert fake_session.calls == 5
    assert len(sleeps) == 4


def test_aod_at_points_prefers_modis_when_token_present(monkeypatch):
    points = pd.DataFrame({"point_id": ["p1"], "lat": [1.0], "lon": [2.0]})

    def fake_modis(pts, start, end, fallback=False, **kwargs):
        return pd.DataFrame({"source": ["modis"]})

    with patch.dict("os.environ", {"LAADS_APP_TOKEN": "fake-token"}):
        with patch.object(openmeteo, "daily_aod_at_points", return_value=pd.DataFrame({"source": ["openmeteo"]})):
            with patch("src.modis_lads_aod.modis_aod_at_points", fake_modis):
                df = openmeteo.aod_at_points(points, "2024-01-01", "2024-01-01")

    assert df["source"].iloc[0] == "modis"


def test_aod_at_points_uses_openmeteo_without_token():
    points = pd.DataFrame({"point_id": ["p1"], "lat": [1.0], "lon": [2.0]})
    with patch.object(openmeteo, "daily_aod_at_points", return_value=pd.DataFrame({"source": ["openmeteo"]})) as mock_fn:
        df = openmeteo.aod_at_points(points, "2024-01-01", "2024-01-01")
    assert df["source"].iloc[0] == "openmeteo"
    mock_fn.assert_called_once()
