from __future__ import annotations
import time
from collections.abc import Iterable
from typing import Any
import numpy as np
import pandas as pd
import requests
from src.constants import INGESTION_OPENAQ_MAX_PAGES
import re
from pathlib import Path
from src.utils import add_local_date, hourly_to_valid_daily, haversine_distance
from src.constants import LABEL_DAILY_VALID_MIN_HOURS

"""OpenAQ v3 ingestion helpers.

Uses the sensor-scoped endpoints (not the deprecated global /measurements).
"""





PM25_UNIT = "ug/m3"
PM25_UNIT_ALIASES = {"ug/m3", "µg/m3", "µg/m³", "ug/m³"}


def _endpoint(base: str, path: str) -> str:
    return f"{base.rstrip('/')}/{path.lstrip('/')}"


def _format_bbox(city_bbox: Iterable[float]) -> str:
    return ",".join(str(x) for x in city_bbox)


def _get(url: str, headers: dict[str, str] | None, params: dict[str, Any]) -> dict[str, Any]:
    """GET with retry budget and rate-limit handling."""
    headers = headers or {}
    for _ in range(6):
        response = requests.get(url, headers=headers, params=params, timeout=30)
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", "5")))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Failed GET after retries: {url}")


def _parse_found(found: Any) -> int | None:
    """OpenAQ sometimes returns found as '>100' when the exact count is unknown.

    Treat any non-integer text (e.g. '>100') as unknown so pagination continues
    until a partial page is returned.
    """
    if found is None:
        return None
    text = str(found).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return None


def _iter_pages(
    url: str,
    headers: dict[str, str] | None,
    params: dict[str, Any],
    limit: int,
    *,
    max_pages: int = INGESTION_OPENAQ_MAX_PAGES,
) -> Iterable[dict[str, Any]]:
    page = 1
    while page <= max_pages:
        page_params = {**params, "limit": limit, "page": page}
        payload = _get(url, headers, page_params)
        results = payload.get("results") or []
        if not results:
            break
        yield from results
        if len(results) < limit:
            break
        meta = payload.get("meta") or {}
        found = _parse_found(meta.get("found"))
        if found is not None and page * limit >= found:
            break
        page += 1
    if page > max_pages:
        raise RuntimeError(f"Pagination exceeded {max_pages} pages for {url}")


def _is_pm25_sensor(sensor: dict[str, Any], pm25_parameter_ids: set[int]) -> bool:
    parameter = sensor.get("parameter") or {}
    parameter_id = parameter.get("id") or sensor.get("parameter_id") or sensor.get("parameterId")
    parameter_name = str(parameter.get("name") or sensor.get("parameter") or "").lower()
    if parameter_id is not None:
        try:
            if int(parameter_id) in pm25_parameter_ids:
                return True
        except (TypeError, ValueError):
            pass
    return parameter_name in {"pm25", "pm2.5", "pm₂.₅"}


def _location_coordinates(location: dict[str, Any]) -> tuple[float | None, float | None]:
    coordinates = location.get("coordinates") or {}
    lat = coordinates.get("latitude") or coordinates.get("lat")
    lon = coordinates.get("longitude") or coordinates.get("lon")
    return lat, lon


def _extract_pm25_sensors(
    location: dict[str, Any],
    pm25_parameter_ids: set[int],
) -> list[str]:
    sensor_ids: list[str] = []
    for sensor in location.get("sensors") or []:
        if _is_pm25_sensor(sensor, pm25_parameter_ids):
            sensor_id = sensor.get("id") or sensor.get("sensor_id") or sensor.get("sensorId")
            if sensor_id is not None:
                sensor_ids.append(str(sensor_id))
    return sensor_ids


def fetch_openaq_locations(
    city_bbox: Iterable[float],
    base: str,
    headers: dict[str, str] | None,
    city: str | None = None,
    pm25_parameter_ids: Iterable[int] = (2,),
    iso: str = "IN",
    limit: int = 100,
) -> pd.DataFrame:
    """Fetch OpenAQ v3 locations in a city bbox and return PM2.5 sensor rows."""
    url = _endpoint(base, "locations")
    params = {
        "iso": iso,
        "parameters_id": ",".join(str(x) for x in pm25_parameter_ids),
        "bbox": _format_bbox(city_bbox),
    }
    rows: list[dict[str, Any]] = []
    pm25_ids = {int(x) for x in pm25_parameter_ids}
    for location in _iter_pages(url, headers, params, limit):
        lat, lon = _location_coordinates(location)
        if lat is None or lon is None:
            continue
        for sensor_id in _extract_pm25_sensors(location, pm25_ids):
            rows.append(
                {
                    "city": city or "",
                    "location_id": str(location.get("id")),
                    "sensor_id": sensor_id,
                    "location_name": location.get("name"),
                    "lat": float(lat),
                    "lon": float(lon),
                    "timezone": location.get("timezone"),
                }
            )
    columns = ["city", "location_id", "sensor_id", "location_name", "lat", "lon", "timezone"]
    return pd.DataFrame(rows, columns=columns).drop_duplicates(["location_id", "sensor_id"])


def _convert_to_ugm3(value: Any, unit: str | None) -> tuple[float | None, str]:
    """Canonicalize PM2.5 mass units; reject non-mass units such as ppm/ppb."""
    if unit in PM25_UNIT_ALIASES:
        return float(value), PM25_UNIT
    return None, str(unit or "")


def _extract_datetime_utc(result: dict[str, Any]) -> str | None:
    for key in ("datetime", "date"):
        value = result.get(key)
        if isinstance(value, dict):
            return value.get("utc") or value.get("datetime") or value.get("local")
        if isinstance(value, str):
            return value
    period = result.get("period") or {}
    for key in ("datetimeFrom", "datetime_from", "from"):
        value = period.get(key)
        if isinstance(value, dict):
            return value.get("utc") or value.get("datetime") or value.get("local")
        if isinstance(value, str):
            return value
    return None


def _extract_unit(result: dict[str, Any]) -> str:
    if result.get("unit") is not None:
        return str(result["unit"])
    parameter = result.get("parameter") or {}
    for key in ("units", "unit"):
        if parameter.get(key) is not None:
            return str(parameter[key])
    return ""


def _extract_coordinates(result: dict[str, Any]) -> tuple[float | None, float | None]:
    coordinates = result.get("coordinates") or {}
    lat = coordinates.get("latitude") or coordinates.get("lat")
    lon = coordinates.get("longitude") or coordinates.get("lon")
    return lat, lon


def fetch_pm25(
    sensor_id: str,
    start: str,
    end: str,
    base: str,
    headers: dict[str, str] | None,
    *,
    location_id: str | None = None,
    city: str | None = None,
    endpoint: str = "hours",
    limit: int = 1000,
) -> pd.DataFrame:
    """Fetch PM2.5 rows for one OpenAQ v3 sensor.

    The endpoint is sensor-scoped by design. This function must not call the
    deprecated/v2-style global /measurements route.
    """
    if endpoint not in {"hours", "measurements"}:
        raise ValueError("endpoint must be 'hours' or 'measurements'")
    url = _endpoint(base, f"sensors/{sensor_id}/{endpoint}")
    params = {"datetime_from": start, "datetime_to": end}
    rows: list[dict[str, Any]] = []
    for result in _iter_pages(url, headers, params, limit):
        value, unit = _convert_to_ugm3(result.get("value"), _extract_unit(result))
        timestamp = _extract_datetime_utc(result)
        if value is None or timestamp is None:
            continue
        lat, lon = _extract_coordinates(result)
        rows.append(
            {
                "city": city,
                "location_id": str(location_id) if location_id is not None else None,
                "sensor_id": str(sensor_id),
                "datetime_utc": timestamp,
                "lat": float(lat) if lat is not None else None,
                "lon": float(lon) if lon is not None else None,
                "pm25": value,
                "unit": PM25_UNIT,
            }
        )
    columns = ["city", "location_id", "sensor_id", "datetime_utc", "lat", "lon", "pm25", "unit"]
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    return df

"""Ingest CPCB station-level 15-minute CSVs from data.opencity.in (CKAN).

Coordinates are joined from OpenAQ v3 CPCB station metadata because the CSVs
do not contain lat/lon.
"""





_openaq_endpoint = _endpoint
_openaq_iter_pages = _iter_pages


def _normalize_name(name: str | None) -> str:
    if not name:
        return ""
    text = str(name).lower()
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def _site_token(name: str | None) -> str:
    """Extract the site identifier before the first comma or dash."""
    if not name:
        return ""
    text = str(name).split(",")[0].split("-")[0].strip().lower()
    return re.sub(r"[^a-z0-9]+", "", text)


def fetch_cpcb_station_locations(
    base: str,
    headers: dict[str, str] | None,
    *,
    provider_id: int = 168,
    iso: str = "IN",
    limit: int = 100,
) -> pd.DataFrame:
    """Fetch CPCB station metadata from OpenAQ v3 (coordinates only)."""
    url = _openaq_endpoint(base, "locations")
    params: dict[str, Any] = {
        "iso": iso,
        "providers_id": str(provider_id),
    }
    rows = []
    for location in _openaq_iter_pages(url, headers, params, limit):
        coords = location.get("coordinates") or {}
        lat = coords.get("latitude")
        lon = coords.get("longitude")
        if lat is None or lon is None:
            continue
        rows.append(
            {
                "location_id": str(location.get("id")),
                "station_name": location.get("name"),
                "lat": float(lat),
                "lon": float(lon),
            }
        )
    df = pd.DataFrame(rows, columns=["location_id", "station_name", "lat", "lon"])
    df["station_name_norm"] = df["station_name"].apply(_normalize_name)
    return df.drop_duplicates("station_name_norm")


def match_station_name(csv_station_name: str, locations: pd.DataFrame) -> dict[str, Any] | None:
    """Fuzzy-match a CSV station name to an OpenAQ CPCB location row.

    Matching order:
      1. Site token equality (text before comma/dash, e.g. 'ITO').
      2. Exact normalized equality.
      3. Mutual substring after removing city/agency suffixes.
      4. Longest common substring >= 8 characters.
    """
    norm = _normalize_name(csv_station_name)
    token = _site_token(csv_station_name)
    if not norm or not token:
        return None

    locations = locations.copy()
    locations["site_token"] = locations["station_name"].apply(_site_token)

    def _row_to_coords(row: pd.Series) -> dict[str, Any]:
        return {
            "location_id": str(row["location_id"]),
            "station_name": row["station_name"],
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
        }

    # 1. site token exact
    mask = locations["site_token"] == token
    if mask.any():
        return _row_to_coords(locations[mask].iloc[0])

    # 2. exact normalized
    mask = locations["station_name_norm"] == norm
    if mask.any():
        return _row_to_coords(locations[mask].iloc[0])

    # 3. substring (avoid matching only on the city name by requiring len >= 4)
    for _, row in locations.iterrows():
        other = row["station_name_norm"]
        if len(token) >= 4 and token in other:
            return _row_to_coords(row)

    # 4. longest common substring heuristic
    best: tuple[int, dict[str, Any] | None] = (0, None)
    for _, row in locations.iterrows():
        other = row["station_name_norm"]
        m, n = len(norm), len(other)
        if m == 0 or n == 0:
            continue
        prev = [0] * (n + 1)
        lcs = 0
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if norm[i - 1] == other[j - 1]:
                    curr[j] = prev[j - 1] + 1
                    lcs = max(lcs, curr[j])
                else:
                    curr[j] = max(curr[j - 1], prev[j])
            prev = curr
        if lcs > best[0]:
            best = (lcs, _row_to_coords(row))

    if best[0] >= 8:
        return best[1]
    return None


def fetch_package_resources(ckan_base_url: str, package_id_or_name: str) -> list[dict[str, Any]]:
    """Return CKAN resources for a package."""
    url = f"{ckan_base_url.rstrip('/')}/package_show"
    response = requests.get(url, params={"id": package_id_or_name}, timeout=30)
    response.raise_for_status()
    result = response.json().get("result") or {}
    return result.get("resources") or []


def _download_with_retry(url: str, path: Path, max_retries: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=120, stream=True)
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            return
        except Exception as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            time.sleep(2**attempt)


def download_resource(resource: dict[str, Any], destination: Path) -> Path:
    """Download a CKAN resource to destination."""
    url = resource.get("url")
    if not url:
        raise ValueError("Resource has no URL")
    name = resource.get("name", "resource.csv")
    safe_name = re.sub(r"[^\w\-_.]", "_", name).strip("_") or "resource.csv"
    path = destination / safe_name
    _download_with_retry(url, path)
    return path


def read_cpcb_csv(
    path: Path,
    *,
    timestamp_col: str = "Timestamp",
    pm25_col: str = "PM2.5 (µg/m³)",
) -> pd.DataFrame:
    """Read a CPCB 15-minute CSV and return a clean hourly DataFrame.

    Columns returned: datetime_utc, pm25, plus any original meteorology columns
    resampled to hourly means.
    """
    df = pd.read_csv(path, low_memory=False)
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in {path.name}")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    df = df.dropna(subset=[timestamp_col])
    df = df.sort_values(timestamp_col)

    # Select numeric columns for resampling (PM2.5, met, gases)
    numeric = df.select_dtypes(include="number").columns.tolist()
    if pm25_col in df.columns and pm25_col not in numeric:
        numeric.append(pm25_col)

    df = df.set_index(timestamp_col)
    hourly = df[numeric].resample("h").mean().reset_index()
    hourly = hourly.rename(columns={timestamp_col: "datetime_utc", pm25_col: "pm25"})
    return hourly


def apply_pm25_qc(
    hourly: pd.DataFrame,
    pm25_col: str = "pm25",
    bounds: tuple[float, float] | None = None,
    flatline_n: int = 6,
) -> pd.DataFrame:
    """Apply hourly PM2.5 quality control.

    1. Drop values outside ``bounds`` (default [2, 1000] µg/m³).
    2. Flag flatline runs of ``flatline_n`` or more identical values.
    3. Flag drift as any day-to-day median change exceeding 3× the 30-day
       rolling median absolute deviation.

    Returns the DataFrame with added boolean columns ``pm25_qc_bound``,
    ``pm25_qc_flatline``, ``pm25_qc_drift`` and a final ``pm25_valid`` flag.
    """
    from src.constants import load_constants

    cfg = load_constants()
    if bounds is None:
        bounds = tuple(cfg["label"]["pm25_bounds"])
    lower, upper = bounds

    df = hourly.copy()
    df["pm25_qc_bound"] = (df[pm25_col] >= lower) & (df[pm25_col] <= upper)

    # Flatline: N consecutive identical readings.
    df["pm25_qc_flatline"] = False
    if not df.empty:
        repeats = (
            df[pm25_col]
            .groupby((df[pm25_col] != df[pm25_col].shift(1)).cumsum())
            .transform("size")
        )
        df["pm25_qc_flatline"] = (repeats >= flatline_n) & df[pm25_col].notna()

    # Drift: daily median outside rolling MAD bounds.
    df["date_ist"] = pd.to_datetime(df["date_ist"]) if "date_ist" in df.columns else pd.NaT
    df["_day"] = pd.to_datetime(df["datetime_utc"]).dt.date
    daily_median = df.groupby("_day")[pm25_col].median()
    rolling_median = daily_median.rolling(window=30, min_periods=7).median()
    rolling_mad = daily_median.rolling(window=30, min_periods=7).apply(
        lambda s: np.median(np.abs(s - np.median(s))), raw=True
    )
    lower_drift = rolling_median - 3 * rolling_mad
    upper_drift = rolling_median + 3 * rolling_mad
    drift_days = daily_median.index[
        (daily_median < lower_drift) | (daily_median > upper_drift)
    ]
    df["pm25_qc_drift"] = df["_day"].isin(drift_days)
    df = df.drop(columns=["_day"])

    df["pm25_valid"] = (
        df["pm25_qc_bound"] & (~df["pm25_qc_flatline"]) & (~df["pm25_qc_drift"])
    )
    return df


def detect_relocations(
    hourly: pd.DataFrame,
    station_col: str = "station_name",
    jump_km: float | None = None,
) -> pd.DataFrame:
    """Split a station into new IDs when coordinates jump by more than ``jump_km``.

    Returns ``hourly`` with a ``station_name`` column where relocated segments
    are suffixed ``_v2``, ``_v3``, etc.
    """
    from src.constants import load_constants

    cfg = load_constants()
    if jump_km is None:
        jump_km = float(cfg["infra"]["relocation_jump_km"])

    if hourly.empty or "lat" not in hourly.columns or "lon" not in hourly.columns:
        return hourly

    df = hourly.sort_values("datetime_utc").copy()
    df["_segment"] = 0
    prev_lat = df["lat"].iloc[0]
    prev_lon = df["lon"].iloc[0]
    segment = 0
    for i in range(1, len(df)):
        lat, lon = df["lat"].iloc[i], df["lon"].iloc[i]
        if pd.notna(lat) and pd.notna(lon) and pd.notna(prev_lat) and pd.notna(prev_lon):
            dist = haversine_distance(prev_lat, prev_lon, lat, lon)
            if dist > jump_km:
                segment += 1
        df.iloc[i, df.columns.get_loc("_segment")] = segment
        if pd.notna(lat) and pd.notna(lon):
            prev_lat, prev_lon = lat, lon

    base_name = str(df[station_col].iloc[0])
    df[station_col] = df.apply(
        lambda r: f"{base_name}_v{r['_segment'] + 1}" if r["_segment"] > 0 else base_name,
        axis=1,
    )
    return df.drop(columns=["_segment"])


def station_csv_to_daily(
    path: Path,
    station_name: str,
    city: str,
    coords: dict[str, Any] | None,
    *,
    timestamp_col: str = "Timestamp",
    pm25_col: str = "PM2.5 (µg/m³)",
    min_hours: int = LABEL_DAILY_VALID_MIN_HOURS,
    apply_qc: bool = True,
    detect_relocation: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (hourly, daily) DataFrames for one station CSV."""
    hourly = read_cpcb_csv(path, timestamp_col=timestamp_col, pm25_col=pm25_col)
    hourly["city"] = city
    hourly["station_name"] = station_name
    hourly["location_id"] = coords.get("location_id") if coords else station_name
    hourly["sensor_id"] = "pm25"
    if coords:
        hourly["lat"] = coords.get("lat")
        hourly["lon"] = coords.get("lon")
        hourly["location_name"] = coords.get("station_name", station_name)

    hourly = add_local_date(hourly, datetime_col="datetime_utc", date_col="date_ist")

    if detect_relocation and coords:
        hourly = detect_relocations(hourly)

    if apply_qc:
        hourly = apply_pm25_qc(hourly)
        # Replace invalid PM2.5 with NaN before daily aggregation.
        invalid = ~hourly["pm25_valid"]
        hourly.loc[invalid, "pm25"] = np.nan

    daily = hourly_to_valid_daily(hourly, min_hours=min_hours, value_col="pm25", date_col="date_ist")
    return hourly, daily


def _resource_station_name(name: str) -> str:
    """Heuristic station name from resource name, e.g. 'ITO CPCB ...' -> 'ITO, Delhi - CPCB'."""
    # Strip common suffixes
    text = re.sub(r"\s+15\s+minute\s+AQI\s+Data.*", "", name, flags=re.IGNORECASE)
    text = re.sub(r"\s+AQI\s+Data.*", "", text, flags=re.IGNORECASE)
    return text.strip()


def build_city_hourly(
    ckan_base_url: str,
    package_id_or_name: str,
    city: str,
    station_locations: pd.DataFrame,
    *,
    start: str,
    end: str,
    cache_dir: Path,
    timestamp_col: str = "Timestamp",
    pm25_col: str = "PM2.5 (µg/m³)",
    min_hours: int = LABEL_DAILY_VALID_MIN_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download long-format CSV resources for a city dataset and return (hourly, daily).

    Skips wide-format archives (e.g. 2017-2023) that lack a Timestamp column.
    Dedupes overlapping timestamps per station. Stations without a coordinate
    match are still ingested but flagged with missing lat/lon.
    """
    resources = fetch_package_resources(ckan_base_url, package_id_or_name)
    csv_resources = [r for r in resources if str(r.get("format", "")).lower() == "csv"]
    # Prefer 2024-25 long-format files; older archives are wide-format and lack PM2.5
    long_resources = [
        r for r in csv_resources
        if "15 minute" in r.get("name", "").lower() or "2024-25" in r.get("name", "")
    ]

    hourly_frames: list[pd.DataFrame] = []
    unmatched: list[str] = []

    for res in long_resources:
        try:
            path = download_resource(res, cache_dir)
        except Exception as exc:
            print(f"WARN: skipping {res.get('name')}: {exc}")
            continue
        # Peek at station name from CSV header
        try:
            peek = pd.read_csv(path, nrows=1, usecols=["Station Name", "City"])
            csv_station_name = str(peek["Station Name"].iloc[0])
            csv_city = str(peek["City"].iloc[0])
        except Exception:
            csv_station_name = _resource_station_name(res.get("name", ""))
            csv_city = city
        if csv_city.lower() != city.lower():
            continue

        coords = match_station_name(csv_station_name, station_locations)
        if coords is None:
            unmatched.append(csv_station_name)
            coords = {"location_id": csv_station_name, "station_name": csv_station_name}

        hourly, _ = station_csv_to_daily(
            path,
            csv_station_name,
            city,
            coords,
            timestamp_col=timestamp_col,
            pm25_col=pm25_col,
            min_hours=min_hours,
        )
        if not hourly.empty:
            hourly_frames.append(hourly)

    if not hourly_frames:
        empty_h = pd.DataFrame(columns=["datetime_utc", "pm25", "city", "station_name", "location_id", "sensor_id", "date_ist"])
        empty_d = pd.DataFrame(columns=["city", "station_name", "date_ist", "pm25", "n_hours", "location_id", "sensor_id", "lat", "lon"])
        return empty_h, empty_d

    all_hourly = pd.concat(hourly_frames, ignore_index=True)
    all_hourly = all_hourly.drop_duplicates(subset=["location_id", "datetime_utc"], keep="first")

    # Filter to study period
    all_hourly["datetime_utc"] = pd.to_datetime(all_hourly["datetime_utc"], utc=True)
    mask = (all_hourly["datetime_utc"] >= pd.Timestamp(start, tz="UTC")) & (
        all_hourly["datetime_utc"] < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    )
    all_hourly = all_hourly[mask].reset_index(drop=True)

    # Re-derive daily after dedup/filter so counts are correct
    all_hourly = add_local_date(all_hourly, datetime_col="datetime_utc", date_col="date_ist")
    all_daily = hourly_to_valid_daily(all_hourly, min_hours=min_hours, value_col="pm25", date_col="date_ist")
    return all_hourly, all_daily
