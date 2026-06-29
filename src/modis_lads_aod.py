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
