from __future__ import annotations

import importlib.util
import os
import random
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import openmeteo_requests
import pandas as pd
import requests
import requests_cache

from src.constants import load_constants

"""Free meteorology and AOD ingestion via Open-Meteo (no API key required).

Open-Meteo serves ERA5 reanalysis weather variables and CAMS global aerosol
optical depth. This module fetches hourly data for batches of points and
aggregates it to daily values aligned with the study's station points.

Endpoints:
- Historical weather: https://archive-api.open-meteo.com/v1/archive
- Air quality (AOD): https://air-quality-api.open-meteo.com/v1/air-quality
"""





ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

_RETRY_CFG = load_constants().get("openmeteo", {})
_MAX_RETRIES = int(_RETRY_CFG.get("max_retries", 5))
_BASE_DELAY = float(_RETRY_CFG.get("base_delay", 10))
_MAX_DELAY = float(_RETRY_CFG.get("max_delay", 300))

_RNG = random.Random()

WEATHER_HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]

AOD_VAR = "aerosol_optical_depth"


def _client() -> Any:
    """Return a cached Open-Meteo client."""
    cache_path = Path(".cache/openmeteo")
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_session = requests_cache.CachedSession(str(cache_path), expire_after=3600)
    return openmeteo_requests.Client(session=cache_session)


def _to_ist_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.tz_convert("Asia/Kolkata").dt.date


def _to_ist_hour(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.tz_convert("Asia/Kolkata").dt.hour


def _is_rate_limit(err: Exception) -> bool:
    """Return True if an exception signals a transient rate limit."""
    response = getattr(err, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if status == 429:
            return True
    headers = getattr(err, "headers", None)
    if headers and "Retry-After" in headers:
        return True
    reason = str(getattr(err, "args", []))
    return "limit exceeded" in reason.lower()


def _exception_headers(err: Exception) -> Any:
    """Extract HTTP headers from an exception if available."""
    headers = getattr(err, "headers", None)
    if headers is not None:
        return headers
    response = getattr(err, "response", None)
    if response is not None:
        return getattr(response, "headers", {})
    return {}


def _response_is_rate_limit(response: Any) -> bool:
    """Return True if an HTTP response is an Open-Meteo rate-limit."""
    status = response.status_code
    if status == 429:
        return True
    if status in (503, 500, 502, 504) or (400 <= status < 500 and status != 404):
        try:
            body = response.json()
        except Exception:
            return False
        return "limit exceeded" in str(body).lower()
    return False


def _rate_limit_sleep(
    headers: Any, attempt: int, base_delay: float, max_delay: float
) -> float:
    """Compute backoff sleep, preferring Retry-After when present."""
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            return min(float(retry_after), max_delay)
        except (ValueError, TypeError):
            pass
    jitter = _RNG.uniform(0, 1)
    return min(base_delay * 2**attempt + jitter, max_delay)


def _fetch_batch(
    url: str,
    base_params: dict[str, Any],
    points: pd.DataFrame,
) -> list[tuple[Any, pd.DataFrame]]:
    """Fetch one Open-Meteo batch for the given points.

    Returns a list of (point_row, hourly_dataframe) in the same order as
    ``points``.
    """
    from openmeteo_requests.Client import WeatherApiResponse, _process_response

    client = _client()
    params = dict(base_params)
    params["latitude"] = ",".join(points["lat"].astype(str))
    params["longitude"] = ",".join(points["lon"].astype(str))
    params["timezone"] = "UTC"
    params["format"] = "flatbuffers"

    for attempt in range(_MAX_RETRIES):
        try:
            response = client._session.get(url, params=params)
        except Exception as err:
            if _is_rate_limit(err):
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(
                        _rate_limit_sleep(
                            _exception_headers(err), attempt, _BASE_DELAY, _MAX_DELAY
                        )
                    )
                    continue
            raise
        if _response_is_rate_limit(response):
            if attempt < _MAX_RETRIES - 1:
                time.sleep(
                    _rate_limit_sleep(response.headers, attempt, _BASE_DELAY, _MAX_DELAY)
                )
                continue
            try:
                body = response.json()
            except Exception:
                body = response.text
            raise openmeteo_requests.OpenMeteoRequestsError(body)
        response.raise_for_status()
        responses = _process_response(response=response, handler=WeatherApiResponse)
        break
    if not isinstance(responses, list):
        responses = [responses]

    results = []
    for row, response in zip(points.itertuples(index=False), responses):
        hourly = response.Hourly()
        times = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        )
        frame = pd.DataFrame({"datetime_utc": times})
        for i, name in enumerate(base_params.get("hourly", [])):
            frame[name] = hourly.Variables(i).ValuesAsNumpy()
        results.append((row, frame))
    return results


def _vector_mean_wind_direction(directions: pd.Series) -> float:
    """Circular mean of wind direction in degrees."""
    rad = np.deg2rad(directions)
    u = np.sin(rad).mean()
    v = np.cos(rad).mean()
    mean_deg = np.rad2deg(np.arctan2(u, v))
    if mean_deg < 0:
        mean_deg += 360
    return mean_deg


def _aggregate_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly weather to daily features (IST calendar day)."""
    hourly = hourly.copy()
    hourly["date_ist"] = _to_ist_date(hourly["datetime_utc"])
    hourly["hour_ist"] = _to_ist_hour(hourly["datetime_utc"])

    agg = {
        "temperature_2m": ["mean", "min", "max"],
        "dew_point_2m": "mean",
        "relative_humidity_2m": "mean",
        "precipitation": "sum",
        "surface_pressure": "mean",
        "wind_speed_10m": "mean",
        "boundary_layer_height": ["mean", "max"],
    }
    daily = hourly.groupby("date_ist").agg(agg).reset_index()
    daily.columns = [
        "date_ist",
        "t2m_mean",
        "t2m_min",
        "t2m_max",
        "d2m_mean",
        "rh_mean",
        "tp_sum",
        "sp_mean",
        "ws10_mean",
        "blh_mean",
        "blh_max",
    ]

    wd_daily = (
        hourly.groupby("date_ist")["wind_direction_10m"]
        .apply(_vector_mean_wind_direction)
        .reset_index(name="wd10_mean")
    )
    daily = daily.merge(wd_daily, on="date_ist", how="left")

    # Satellite overpass window (local 10:00–14:00) for physics loss.
    overpass = hourly[(hourly["hour_ist"] >= 10) & (hourly["hour_ist"] <= 14)]
    if not overpass.empty:
        overpass_daily = (
            overpass.groupby("date_ist")
            .agg(rh_overpass=("relative_humidity_2m", "mean"),
                 blh_overpass=("boundary_layer_height", "mean"))
            .reset_index()
        )
        daily = daily.merge(overpass_daily, on="date_ist", how="left")
    else:
        daily["rh_overpass"] = np.nan
        daily["blh_overpass"] = np.nan

    return daily


def _aggregate_aod(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly AOD to daily mean and valid-hour count (IST day)."""
    hourly = hourly.copy()
    hourly["date_ist"] = _to_ist_date(hourly["datetime_utc"])
    daily = (
        hourly.groupby("date_ist")
        .agg(aod_550_mean=(AOD_VAR, "mean"), aod_550_count=(AOD_VAR, "count"))
        .reset_index()
    )
    daily["aod_550_mean"] = daily["aod_550_mean"].replace({0: np.nan})
    return daily


def daily_weather_at_points(
    points: pd.DataFrame,
    start: str,
    end: str,
    batch_size: int = 10,
    sleep_s: float = 2.0,
) -> pd.DataFrame:
    """Return daily weather features for each point in ``points``.

    ``points`` columns: lat, lon, and optionally point_id.
    """
    params = {
        "start_date": start,
        "end_date": end,
        "hourly": WEATHER_HOURLY_VARS,
    }
    frames = []
    for i in range(0, len(points), batch_size):
        batch = points.iloc[i : i + batch_size].reset_index(drop=True)
        for row, hourly in _fetch_batch(ARCHIVE_URL, params, batch):
            daily = _aggregate_weather(hourly)
            daily["point_id"] = getattr(row, "point_id", i)
            daily["lat"] = float(row.lat)
            daily["lon"] = float(row.lon)
            frames.append(daily)
        if sleep_s:
            time.sleep(sleep_s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def daily_aod_at_points(
    points: pd.DataFrame,
    start: str,
    end: str,
    batch_size: int = 10,
    sleep_s: float = 2.0,
) -> pd.DataFrame:
    """Return daily mean AOD (550 nm) for each point in ``points``."""
    params = {
        "start_date": start,
        "end_date": end,
        "hourly": [AOD_VAR],
    }
    frames = []
    for i in range(0, len(points), batch_size):
        batch = points.iloc[i : i + batch_size].reset_index(drop=True)
        for row, hourly in _fetch_batch(AIR_QUALITY_URL, params, batch):
            daily = _aggregate_aod(hourly)
            daily["point_id"] = getattr(row, "point_id", i)
            daily["lat"] = float(row.lat)
            daily["lon"] = float(row.lon)
            frames.append(daily)
        if sleep_s:
            time.sleep(sleep_s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def aod_at_points(
    points: pd.DataFrame,
    start: str,
    end: str,
    source: str = "auto",
    **kwargs: Any,
) -> pd.DataFrame:
    """Fetch daily AOD for each point, preferring free MODIS when configured.

    Parameters
    ----------
    source : {"auto", "openmeteo", "modis"}
        * ``auto`` uses MODIS/LADS if ``LAADS_APP_TOKEN`` is set and ``pyhdf`` is
          installed; otherwise Open-Meteo/CAMS.
        * ``openmeteo`` always uses Open-Meteo/CAMS.
        * ``modis`` always uses MODIS/LADS (raises if unavailable).
    """
    if source == "openmeteo":
        return daily_aod_at_points(points, start, end, **kwargs)
    if source == "modis":
        return modis_aod_at_points(points, start, end, **kwargs)

    if source != "auto":
        raise ValueError(f"Unknown AOD source: {source!r}")

    if os.environ.get("LAADS_APP_TOKEN"):
        try:
            return modis_aod_at_points(points, start, end, **kwargs)
        except (ImportError, RuntimeError):
            pass
    return daily_aod_at_points(points, start, end, **kwargs)


"""MODIS / LAADS MCD19A2 AOD ingestion (optional high-resolution AOD)."""


_LADS = load_constants().get("ingestion", {}).get("lads_modis", {})
_PRODUCT = str(_LADS.get("product", "MCD19A2"))
_COLLECTION = str(_LADS.get("collection", "61"))
_COLLECTION_PAD = _COLLECTION.zfill(3)
_ARCHIVE_URL = str(
    _LADS.get(
        "archive_url",
        "https://ladsweb.modaps.eosdis.nasa.gov/api/v2/content/archives/allData",
    )
)
_DOWNLOAD_URL = str(
    _LADS.get(
        "download_url",
        "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData",
    )
)
_BUFFER_M = int(_LADS.get("buffer_meters", 3000))
_QA_MIN = int(_LADS.get("qa_min", 0))
_SDS_AOD = str(_LADS.get("sds_aod_550", "Optical_Depth_055"))
_SDS_QA = str(_LADS.get("sds_qa", "AOD_QA"))
_DEFAULT_CACHE = Path(str(_LADS.get("cache_dir", "data/raw/lads_mcd19a2")))

# MODIS sinusoidal grid constants (sphere radius in metres)
_SIN_R = 6371007.181
_TILE_W = 1111950.519667
_TILE_H = 1111950.519667
_X_MIN = -20015109.355798
_Y_MAX = 10007554.677398


def _token() -> str | None:
    """Return the NASA LAADS application token from the environment."""
    return os.environ.get("LAADS_APP_TOKEN")


def _latlon_to_sinusoidal(lat: float, lon: float) -> tuple[float, float]:
    """Project WGS84 lat/lon to MODIS sinusoidal x/y in metres."""
    lat_r = np.deg2rad(float(lat))
    lon_r = np.deg2rad(float(lon))
    x = _SIN_R * lon_r * np.cos(lat_r)
    y = _SIN_R * lat_r
    return float(x), float(y)


def latlon_to_modis_tile(lat: float, lon: float) -> tuple[int, int]:
    """Return the MODIS tile (h, v) that contains the WGS84 point."""
    x, y = _latlon_to_sinusoidal(lat, lon)
    h = int(np.floor((x - _X_MIN) / _TILE_W))
    v = int(np.floor((_Y_MAX - y) / _TILE_H))
    h = max(0, min(35, h))
    v = max(0, min(17, v))
    return h, v


def _list_lads_files(
    year: int,
    doy: int,
    tile_h: int,
    tile_v: int,
    token: str | None = None,
    max_retries: int = 3,
) -> list[str]:
    """List matching MCD19A2 HDF filenames for a tile and Julian day."""
    url = f"{_ARCHIVE_URL}/{_COLLECTION}/{_PRODUCT}/{year}/{doy:03d}.json"
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    session = requests.Session()
    for attempt in range(max_retries):
        try:
            response = session.get(url, headers=headers, timeout=60)
            if response.status_code in (429, 503, 502, 504) and attempt < max_retries - 1:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            payload = response.json()
            break
        except requests.HTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status in (429, 503, 502, 504) and attempt < max_retries - 1:
                time.sleep(2**attempt)
                continue
            raise
    else:
        raise RuntimeError(f"Failed to list LAADS files after {max_retries} attempts")

    pattern = re.compile(
        rf"{_PRODUCT}\.A{year}{doy:03d}\.h{tile_h:02d}v{tile_v:02d}\.{_COLLECTION_PAD}\..*\.hdf"
    )
    return [
        item["name"]
        for item in payload.get("content", [])
        if pattern.match(item.get("name", ""))
    ]


def _download_lads_file(
    filename: str,
    year: int,
    doy: int,
    token: str | None = None,
    cache_dir: Path | str | None = None,
) -> Path:
    """Download a single LAADS HDF file to the local cache and return its path."""
    cache_dir = Path(cache_dir or _DEFAULT_CACHE)
    dest = cache_dir / _PRODUCT / _COLLECTION / str(year) / f"{doy:03d}" / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = f"{_DOWNLOAD_URL}/{_COLLECTION}/{_PRODUCT}/{year}/{doy:03d}/{filename}"
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=headers, stream=True, timeout=300) as response:
        response.raise_for_status()
        with dest.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest


def _import_pyhdf() -> tuple[Any, Any]:
    """Import pyhdf lazily; raise a clear error if missing."""
    if importlib.util.find_spec("pyhdf") is None:
        raise ImportError(
            "pyhdf is required to read MCD19A2 HDF4 files. "
            "Install it with: pip install pyhdf"
        )
    from pyhdf.SD import SD, SDC  # type: ignore[import-not-found]
    return SD, SDC


def _read_mcd19a2_sds(
    hdf_path: Path, sds_name: str = _SDS_AOD
) -> tuple[np.ndarray, Any]:
    """Read an SDS from an MCD19A2 HDF4 file and apply scale/offset/fill."""
    SD, SDC = _import_pyhdf()
    hdf = SD(str(hdf_path), SDC.READ)
    sds = hdf.select(sds_name)
    data = sds.get().astype(np.float64)
    attrs = sds.attributes(full=1)

    fill_value = attrs["_FillValue"][0]
    valid_range = attrs["valid_range"][0]
    scale_factor = attrs["scale_factor"][0]
    add_offset = attrs.get("add_offset", [0.0])[0]

    invalid = (data < valid_range[0]) | (data > valid_range[1]) | (data == fill_value)
    data[invalid] = np.nan
    data = (data - add_offset) * scale_factor
    return data, hdf


def _tile_sinusoidal_grids(hdf: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the sinusoidal x and y coordinate grids for the tile."""
    SD, SDC = _import_pyhdf()
    meta = hdf.attributes(full=1)["StructMetadata.0"][0]

    ul_match = re.search(
        r"UpperLeftPointMtrs=\(([+-]?\d+\.\d+),([+-]?\d+\.\d+)\)", meta
    )
    lr_match = re.search(
        r"LowerRightMtrs=\(([+-]?\d+\.\d+),([+-]?\d+\.\d+)\)", meta
    )
    if not ul_match or not lr_match:
        raise ValueError("Could not parse tile extents from StructMetadata.0")

    x0, y0 = float(ul_match.group(1)), float(ul_match.group(2))
    x1, y1 = float(lr_match.group(1)), float(lr_match.group(2))

    sds = hdf.select(_SDS_AOD)
    shape = sds.get().shape
    rows, cols = shape[-2], shape[-1]
    x = np.linspace(x0, x1, cols)
    y = np.linspace(y0, y1, rows)
    return np.meshgrid(x, y)


def _qa_acceptable(qa: np.ndarray, qa_min: int) -> np.ndarray:
    """Return mask of MCD19A2 AOD_QA pixels meeting the configured threshold."""
    aod_qa = (qa.astype(np.uint16) >> 8) & 0xF
    return aod_qa <= qa_min


def _extract_mcd19a2_buffer(
    hdf_path: Path,
    lat: float,
    lon: float,
    radius_m: float = _BUFFER_M,
    qa_min: int = _QA_MIN,
) -> dict[str, Any]:
    """Compute 3 km buffer statistics for MCD19A2 AOD at a WGS84 point."""
    aod, hdf = _read_mcd19a2_sds(hdf_path, _SDS_AOD)
    qa, _ = _read_mcd19a2_sds(hdf_path, _SDS_QA)

    # Average across orbit overpasses (first dimension) for a daily value.
    if aod.ndim == 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            aod = np.nanmean(aod, axis=0)
    if qa.ndim == 3:
        qa = qa[0]

    xv, yv = _tile_sinusoidal_grids(hdf)
    px, py = _latlon_to_sinusoidal(lat, lon)

    in_buffer = (xv - px) ** 2 + (yv - py) ** 2 <= radius_m**2
    valid = in_buffer & _qa_acceptable(qa, qa_min) & np.isfinite(aod)

    values = aod[valid]
    count = int(values.size)
    if count == 0:
        return {"mean": np.nan, "std": np.nan, "count": 0, "valid_fraction": 0.0}

    mean = float(np.nanmean(values))
    std = float(np.nanstd(values)) if count > 1 else np.nan
    valid_fraction = float(count / in_buffer.sum())
    return {"mean": mean, "std": std, "count": count, "valid_fraction": valid_fraction}


def modis_aod_at_points(
    points: pd.DataFrame,
    start: str,
    end: str,
    buffer_m: int = _BUFFER_M,
) -> pd.DataFrame:
    """Return daily 3 km buffer AOD statistics for each point.

    If ``LAADS_APP_TOKEN`` or ``pyhdf`` is unavailable and ``fallback`` is True,
    delegates to the free Open-Meteo/CAMS AOD path.
    """
    token = _token()
    if not token:
        raise RuntimeError("LAADS_APP_TOKEN is required for MODIS AOD")

    try:
        _import_pyhdf()
    except ImportError as exc:
        raise ImportError(
            "pyhdf is required to read MCD19A2 HDF4 files. "
            "Install it with: pip install pyhdf"
        ) from exc

    required = {"lat", "lon"}
    missing = required - set(points.columns)
    if missing:
        raise ValueError(f"points DataFrame is missing required columns: {missing}")

    pts = points.copy().reset_index(drop=True)
    pts["h"], pts["v"] = zip(
        *pts.apply(lambda r: latlon_to_modis_tile(r["lat"], r["lon"]), axis=1)
    )

    dates = pd.date_range(start, end, freq="D")
    rows: list[dict[str, Any]] = []

    for date in dates:
        year = date.year
        doy = date.dayofyear
        for (h, v), grp in pts.groupby(["h", "v"]):
            files = _list_lads_files(year, doy, h, v, token)
            if not files:
                for _, p in grp.iterrows():
                    rows.append(_make_row(p, date, np.nan, np.nan, 0, 0.0))
                continue
            hdf_path = _download_lads_file(files[0], year, doy, token)
            for _, p in grp.iterrows():
                stats = _extract_mcd19a2_buffer(hdf_path, p["lat"], p["lon"], buffer_m)
                rows.append(
                    _make_row(
                        p,
                        date,
                        stats["mean"],
                        stats["std"],
                        stats["count"],
                        stats["valid_fraction"],
                    )
                )

    return pd.DataFrame(rows)


def _make_row(
    p: pd.Series,
    date: pd.Timestamp,
    mean: float,
    std: float,
    count: int,
    valid_fraction: float,
) -> dict[str, Any]:
    return {
        "date_ist": date.date(),
        "aod_550_mean": mean,
        "aod_550_std": std,
        "aod_550_count": count,
        "aod_550_valid_fraction": valid_fraction,
        "point_id": p.get("point_id", p.name),
        "lat": float(p["lat"]),
        "lon": float(p["lon"]),
    }
