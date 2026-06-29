"""Free NASA LAADS DAAC MODIS MCD19A2 AOD ingestion.

This module provides an optional, no-cost alternative to Google Earth Engine
for MODIS MAIAC AOD at ~1 km resolution. It downloads HDF4 files from the
NASA LAADS DAAC archive and computes 3 km buffer statistics around station
points. If the NASA token or the ``pyhdf`` reader is unavailable, it falls
back to the Open-Meteo/CAMS AOD path.
"""

from __future__ import annotations

import logging
import os
import re
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.constants import load_constants

LOGGER = logging.getLogger(__name__)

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
    try:
        from pyhdf.SD import SD, SDC  # type: ignore[import-not-found]
        return SD, SDC
    except Exception as exc:
        raise ImportError(
            "pyhdf is required to read MCD19A2 HDF4 files. "
            "Install it with: pip install pyhdf"
        ) from exc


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
    fallback: bool = True,
) -> pd.DataFrame:
    """Return daily 3 km buffer AOD statistics for each point.

    If ``LAADS_APP_TOKEN`` or ``pyhdf`` is unavailable and ``fallback`` is True,
    delegates to the free Open-Meteo/CAMS AOD path.
    """
    token = _token()
    if not token:
        LOGGER.warning("LAADS_APP_TOKEN not set; falling back to Open-Meteo/CAMS AOD")
        if fallback:
            from src.satellite_meteo import daily_aod_at_points
            return daily_aod_at_points(points, start, end)
        raise RuntimeError("LAADS_APP_TOKEN is required when fallback=False")

    try:
        _import_pyhdf()
    except ImportError as exc:
        LOGGER.warning("pyhdf unavailable; falling back to Open-Meteo/CAMS AOD: %s", exc)
        if fallback:
            from src.satellite_meteo import daily_aod_at_points
            return daily_aod_at_points(points, start, end)
        raise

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
