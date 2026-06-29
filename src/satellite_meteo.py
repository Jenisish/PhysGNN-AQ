from __future__ import annotations
import os
import random
import time
from pathlib import Path
from typing import Any
import numpy as np
import openmeteo_requests
import pandas as pd
import requests_cache
from src.constants import load_constants
import zipfile
import requests
import xarray as xr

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
    from openmeteo_requests.Client import _process_response, WeatherApiResponse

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

"""Global Human Settlement Layer (GHSL) static features.

Uses the freely available GHS-BUILT-S R2023A built-up surface grid at 30 arc-sec
(~1 km) resolution in WGS84. Download is one-time and cached locally.
"""




BUILT_UP_URL = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
    "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_4326_30ss/V1-0/"
    "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_30ss_V1_0.zip"
)


def _download(url: str, target: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file with a simple progress indicator."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with target.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r{target.name}: {pct:.1f}%", end="")
    print()
    return target


def _extract_tif(zip_path: Path) -> Path:
    """Extract the first GeoTIFF found in the zip archive."""
    with zipfile.ZipFile(zip_path) as z:
        tif_members = [m for m in z.namelist() if m.lower().endswith(".tif")]
        if not tif_members:
            raise RuntimeError(f"No GeoTIFF found in {zip_path}")
        target = zip_path.parent / tif_members[0]
        if target.exists():
            return target
        z.extract(tif_members[0], zip_path.parent)
    return target


def ensure_built_up_raster(output_dir: Path | str) -> Path:
    """Download and extract the GHSL built-up surface raster."""
    output_dir = Path(output_dir)
    zip_path = output_dir / Path(BUILT_UP_URL).name
    _download(BUILT_UP_URL, zip_path)
    return _extract_tif(zip_path)


def ghsl_at_points(
    points: pd.DataFrame,
    tif_path: Path | str,
    value_col: str = "built_up_m2",
) -> pd.DataFrame:
    """Sample a GHSL raster at point locations.

    ``points`` must contain ``lat`` and ``lon`` and optionally ``point_id``.
    Returns a copy with an added ``value_col`` column.
    """
    import rasterio
    from rasterio.sample import sample_gen

    tif_path = Path(tif_path)
    coords = [(float(lon), float(lat)) for lat, lon in zip(points["lat"], points["lon"])]
    with rasterio.open(tif_path) as src:
        values = list(sample_gen(src, coords))
    result = points.copy()
    result[value_col] = [float(v[0]) if v[0] is not None else 0.0 for v in values]
    return result


def built_up_features_at_points(
    points: pd.DataFrame,
    cache_dir: Path | str = "../data/raw/ghsl",
) -> pd.DataFrame:
    """Convenience wrapper: download/cache GHSL built-up and sample at points."""
    cache_dir = Path(cache_dir)
    tif_path = ensure_built_up_raster(cache_dir)
    return ghsl_at_points(points, tif_path)





# Short names -> CDS variable names.
MEAN_VARIABLES = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "blh": "boundary_layer_height",
    "sp": "surface_pressure",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
}

SUM_VARIABLES = {
    "tp": "total_precipitation",
}


def _compute_rh(t2m: xr.DataArray, d2m: xr.DataArray) -> xr.DataArray:
    """Relative humidity (%) from 2m temperature and dewpoint (K)."""
    # August-Roche-Magnus approximation
    es = 6.1094 * (10 ** ((7.5 * (t2m - 273.15)) / (237.3 + (t2m - 273.15))))
    ea = 6.1094 * (10 ** ((7.5 * (d2m - 273.15)) / (237.3 + (d2m - 273.15))))
    return (ea / es) * 100


def era5_to_dataframe(
    nc_paths: dict[str, list[Path]],
    points: pd.DataFrame,
) -> pd.DataFrame:
    """Sample ERA5 daily variables at point locations.

    ``points`` must contain ``lat`` and ``lon`` and optionally ``point_id``.
    Returns a DataFrame with columns ``date_utc``, ``point_id``, ``lat``,
    ``lon`` and meteorological variables.
    """
    if not nc_paths.get("mean"):
        return pd.DataFrame()

    ds_mean = xr.open_mfdataset(
        [str(p) for p in nc_paths["mean"]],
        combine="by_coords",
    )
    rename_mean = {v: k for k, v in MEAN_VARIABLES.items() if v in ds_mean.data_vars}
    ds_mean = ds_mean.rename(rename_mean)

    if nc_paths.get("sum"):
        ds_sum = xr.open_mfdataset(
            [str(p) for p in nc_paths["sum"]],
            combine="by_coords",
        )
        rename_sum = {v: k for k, v in SUM_VARIABLES.items() if v in ds_sum.data_vars}
        ds_sum = ds_sum.rename(rename_sum)
        ds = xr.merge([ds_mean, ds_sum])
    else:
        ds = ds_mean

    if "t2m" in ds and "d2m" in ds:
        ds["rh"] = _compute_rh(ds["t2m"], ds["d2m"])

    if "u10" in ds and "v10" in ds:
        ds["ws10"] = (ds["u10"] ** 2 + ds["v10"] ** 2) ** 0.5

    lats = points["lat"].astype(float).values
    lons = points["lon"].astype(float).values
    sampled = ds.sel(
        latitude=xr.DataArray(lats, dims="point"),
        longitude=xr.DataArray(lons, dims="point"),
        method="nearest",
    )

    time_var = "valid_time" if "valid_time" in ds.coords else "time"
    frames = []
    for var in ds.data_vars:
        da = sampled[var]
        df = da.to_dataframe(name=var).reset_index()
        frames.append(df[[time_var, "point", var]])

    if not frames:
        return pd.DataFrame()

    merged = frames[0]
    for r in frames[1:]:
        merged = merged.merge(r, on=[time_var, "point"], how="outer")

    merged["point_id"] = points.iloc[merged["point"].astype(int)]["point_id"].values
    merged["lat"] = lats[merged["point"].astype(int)]
    merged["lon"] = lons[merged["point"].astype(int)]
    merged = merged.rename(columns={time_var: "date_utc"})
    merged["date_utc"] = pd.to_datetime(merged["date_utc"]).dt.date

    keep = ["date_utc", "point_id", "lat", "lon"] + [
        c for c in merged.columns if c not in ["date_utc", "point_id", "lat", "lon", "point"]
    ]
    return merged[keep].reset_index(drop=True)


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
        from src.modis_lads_aod import modis_aod_at_points
        return modis_aod_at_points(points, start, end, fallback=False, **kwargs)

    if source != "auto":
        raise ValueError(f"Unknown AOD source: {source!r}")

    if os.environ.get("LAADS_APP_TOKEN"):
        try:
            from src.modis_lads_aod import modis_aod_at_points
            return modis_aod_at_points(points, start, end, fallback=False, **kwargs)
        except ImportError:
            pass
    return daily_aod_at_points(points, start, end, **kwargs)
