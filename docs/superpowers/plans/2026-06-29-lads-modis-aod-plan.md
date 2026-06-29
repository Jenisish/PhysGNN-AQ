# Free MODIS MCD19A2 AOD Ingestion — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional, free NASA LAADS DAAC MODIS MCD19A2 AOD ingestion module that computes 3 km buffer statistics per station/day and falls back to Open-Meteo/CAMS AOD when the NASA token or HDF reader is unavailable.

**Architecture:** A new focused module `src/modis_lads_aod.py` handles tile mapping, LAADS archive listing/download, and HDF4 buffer extraction. `src/satellite_meteo.py` exposes a dispatcher `aod_at_points(source="auto")` that prefers LAADS when configured and otherwise reuses the existing Open-Meteo path. Constants live in `configs/frozen_constants.yaml` and are loaded lazily so the module remains optional.

**Tech Stack:** Python 3.11, `requests`, `numpy`, `pandas`, optional `pyhdf`, optional `pyproj`. No new required dependencies.

---

## File map

| File | Responsibility |
|---|---|
| `configs/frozen_constants.yaml` | New `lads_modis` constants (product, collection, URLs, buffer radius, QA threshold, cache dir). |
| `src/modis_lads_aod.py` | Tile mapping, LAADS listing/download, HDF4 buffer extraction, public `modis_aod_at_points` entry point. |
| `src/satellite_meteo.py` | New `aod_at_points(source="auto"\|"openmeteo"\|"modis")` dispatcher; existing Open-Meteo functions unchanged. |
| `tests/test_modis_lads_aod.py` | Unit tests for tile mapping, archive listing, buffer stats, fallback path. |
| `notebooks/02_ingestion_satellite_meteo.ipynb` | Replace direct `daily_aod_at_points` calls with `aod_at_points(source="auto")` and document token setup. |

---

## Task 1: Add LAADS MODIS constants

**Files:**
- Modify: `configs/frozen_constants.yaml`
- Test: `tests/test_modis_lads_aod.py` (constants loaded in Task 8)

- [ ] **Step 1: Insert `lads_modis` block under `ingestion:`**

```yaml
lads_modis:
  product: MCD19A2
  collection: "61"
  base_url: "https://ladsweb.modaps.eosdis.nasa.gov"
  archive_url: "https://ladsweb.modaps.eosdis.nasa.gov/api/v2/content/archives/allData"
  download_url: "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData"
  buffer_meters: 3000
  qa_min: 0           # accept only "best quality" AOD (bits 8-11 == 0000)
  cache_dir: "data/raw/lads_mcd19a2"
  sds_aod_550: "Optical_Depth_055"
  sds_qa: "AOD_QA"
```

- [ ] **Step 2: Verify YAML loads cleanly**

Run: `python3 -c "from src.constants import load_constants; print(load_constants()['lads_modis']['product'])"`
Expected output: `MCD19A2`

- [ ] **Step 3: Commit**

```bash
git add configs/frozen_constants.yaml
git commit -m "config: add lads_modis constants for free MODIS AOD ingestion"
```

---

## Task 2: Create `src/modis_lads_aod.py` — tile mapping

**Files:**
- Create: `src/modis_lads_aod.py`
- Test: `tests/test_modis_lads_aod.py`

- [ ] **Step 1: Write the failing test for tile mapping**

In `tests/test_modis_lads_aod.py`:

```python
from __future__ import annotations

import pytest

from src.modis_lads_aod import latlon_to_modis_tile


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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_modis_lads_aod.py::test_latlon_to_modis_tile -v`
Expected: `ImportError` or `ModuleNotFoundError`.

- [ ] **Step 3: Implement tile mapping**

Create `src/modis_lads_aod.py`:

```python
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

_LADS = load_constants().get("lads_modis", {})
_PRODUCT = str(_LADS.get("product", "MCD19A2"))
_COLLECTION = str(_LADS.get("collection", "61"))
_ARCHIVE_URL = str(_LADS.get("archive_url", "https://ladsweb.modaps.eosdis.nasa.gov/api/v2/content/archives/allData"))
_DOWNLOAD_URL = str(_LADS.get("download_url", "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData"))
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_modis_lads_aod.py::test_latlon_to_modis_tile -v`
Expected: PASS for all three cities.

- [ ] **Step 5: Commit**

```bash
git add src/modis_lads_aod.py tests/test_modis_lads_aod.py
git commit -m "feat: MODIS sinusoidal tile mapping for LADS MCD19A2"
```

---

## Task 3: Add LAADS archive listing

**Files:**
- Modify: `src/modis_lads_aod.py`
- Test: `tests/test_modis_lads_aod.py`

- [ ] **Step 1: Write the failing test for archive listing**

In `tests/test_modis_lads_aod.py`:

```python
from unittest.mock import patch

from src.modis_lads_aod import _list_lads_files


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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_modis_lads_aod.py::test_list_lads_files_parses_json_content -v`
Expected: `NameError: name '_list_lads_files' is not defined`.

- [ ] **Step 3: Implement archive listing**

Append to `src/modis_lads_aod.py`:

```python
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
        rf"{_PRODUCT}\.A{year}{doy:03d}\.h{tile_h:02d}v{tile_v:02d}\.{_COLLECTION}\..*\.hdf"
    )
    return [
        item["name"]
        for item in payload.get("content", [])
        if pattern.match(item.get("name", ""))
    ]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_modis_lads_aod.py::test_list_lads_files_parses_json_content -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/modis_lads_aod.py tests/test_modis_lads_aod.py
git commit -m "feat: list LAADS MCD19A2 files via JSON API"
```

---

## Task 4: Add file download and cache

**Files:**
- Modify: `src/modis_lads_aod.py`
- Test: `tests/test_modis_lads_aod.py`

- [ ] **Step 1: Write the failing test for download**

In `tests/test_modis_lads_aod.py`:

```python
from pathlib import Path
from unittest.mock import patch, Mock

from src.modis_lads_aod import _download_lads_file


def test_download_lads_file_caches_and_uses_token(tmp_path):
    filename = "MCD19A2.A2024001.h24v06.061.2024001000000.hdf"

    class FakeResponse:
        status_code = 200
        headers = {}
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_modis_lads_aod.py::test_download_lads_file_caches_and_uses_token -v`
Expected: `NameError`.

- [ ] **Step 3: Implement download with cache**

Append to `src/modis_lads_aod.py`:

```python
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_modis_lads_aod.py::test_download_lads_file_caches_and_uses_token -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/modis_lads_aod.py tests/test_modis_lads_aod.py
git commit -m "feat: download and cache LAADS MCD19A2 HDF files"
```

---

## Task 5: Add HDF4 extraction and 3 km buffer statistics

**Files:**
- Modify: `src/modis_lads_aod.py`
- Test: `tests/test_modis_lads_aod.py`

- [ ] **Step 1: Write the failing test for buffer extraction**

In `tests/test_modis_lads_aod.py`:

```python
import numpy as np

from src.modis_lads_aod import _extract_mcd19a2_buffer


def test_extract_mcd19a2_buffer_computes_mean_std_count(monkeypatch):
    """Buffer stats should average valid AOD pixels inside the radius."""
    # Build a synthetic 10x10 sinusoidal tile around (0,0).
    aod = np.full((1, 10, 10), np.nan)
    aod[0, 4:7, 4:7] = 0.5
    qa = np.zeros((1, 10, 10), dtype=np.uint16)

    def _fake_read(path):
        return aod, None

    def _fake_geo(hdf):
        # x/y grids in metres centred on 500 m spacing.
        x = np.linspace(-5000, 5000, 10)
        y = np.linspace(5000, -5000, 10)
        xv, yv = np.meshgrid(x, y)
        return xv, yv

    monkeypatch.setattr("src.modis_lads_aod._read_mcd19a2_sds", _fake_read)
    monkeypatch.setattr("src.modis_lads_aod._tile_sinusoidal_grids", _fake_geo)

    stats = _extract_mcd19a2_buffer(Path("fake.hdf"), lat=0.0, lon=0.0, radius_m=3000)
    assert stats["count"] == 9
    np.testing.assert_allclose(stats["mean"], 0.5)
    assert np.isnan(stats["std"])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_modis_lads_aod.py::test_extract_mcd19a2_buffer_computes_mean_std_count -v`
Expected: `NameError`.

- [ ] **Step 3: Implement HDF reading and buffer extraction**

Append to `src/modis_lads_aod.py`:

```python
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


def _read_mcd19a2_sds(hdf_path: Path, sds_name: str = _SDS_AOD) -> tuple[np.ndarray, Any]:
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_modis_lads_aod.py::test_extract_mcd19a2_buffer_computes_mean_std_count -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/modis_lads_aod.py tests/test_modis_lads_aod.py
git commit -m "feat: extract 3km-buffer AOD stats from MCD19A2 HDF4"
```

---

## Task 6: Add public entry point and Open-Meteo fallback

**Files:**
- Modify: `src/modis_lads_aod.py`
- Test: `tests/test_modis_lads_aod.py`

- [ ] **Step 1: Write the failing test for the public function**

In `tests/test_modis_lads_aod.py`:

```python
import pandas as pd

from src.modis_lads_aod import modis_aod_at_points


def test_modis_aod_at_points_falls_back_to_openmeteo_without_token(monkeypatch):
    points = pd.DataFrame({"point_id": ["p1"], "lat": [28.65], "lon": [77.10]})
    fallback_called = {"args": None}

    def fake_daily_aod_at_points(pts, start, end, **kwargs):
        fallback_called["args"] = (pts, start, end)
        return pd.DataFrame({
            "date_ist": pd.to_datetime(["2024-01-01"]).date,
            "aod_550_mean": [0.3],
            "aod_550_count": [1],
            "point_id": ["p1"],
            "lat": [28.65],
            "lon": [77.10],
        })

    monkeypatch.setattr("src.modis_lads_aod.daily_aod_at_points", fake_daily_aod_at_points)
    df = modis_aod_at_points(points, "2024-01-01", "2024-01-01")

    assert fallback_called["args"] is not None
    assert "aod_550_mean" in df.columns
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_modis_lads_aod.py::test_modis_aod_at_points_falls_back_to_openmeteo_without_token -v`
Expected: `NameError`.

- [ ] **Step 3: Implement the public entry point**

Append to `src/modis_lads_aod.py`:

```python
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
    pts["h"], pts["v"] = zip(*pts.apply(lambda r: latlon_to_modis_tile(r["lat"], r["lon"]), axis=1))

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
                rows.append(_make_row(p, date, stats["mean"], stats["std"], stats["count"], stats["valid_fraction"]))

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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_modis_lads_aod.py::test_modis_aod_at_points_falls_back_to_openmeteo_without_token -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/modis_lads_aod.py tests/test_modis_lads_aod.py
git commit -m "feat: public modis_aod_at_points with Open-Meteo fallback"
```

---

## Task 7: Wire dispatcher into `src/satellite_meteo.py`

**Files:**
- Modify: `src/satellite_meteo.py`
- Test: `tests/test_openmeteo.py` (existing tests should still pass)

- [ ] **Step 1: Add dispatcher function**

In `src/satellite_meteo.py`, after `daily_aod_at_points`:

```python
import os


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
```

- [ ] **Step 2: Add a test for the dispatcher**

In `tests/test_openmeteo.py`:

```python
from unittest.mock import patch

import src.satellite_meteo as openmeteo


def test_aod_at_points_prefers_modis_when_token_present(monkeypatch):
    monkeypatch.setenv("LAADS_APP_TOKEN", "fake-token")
    points = pd.DataFrame({"point_id": ["p1"], "lat": [1.0], "lon": [2.0]})

    def fake_modis(pts, start, end, fallback=False, **kwargs):
        return pd.DataFrame({"source": ["modis"]})

    with patch.dict("os.environ", {"LAADS_APP_TOKEN": "fake-token"}):
        with patch.object(openmeteo, "daily_aod_at_points", return_value=pd.DataFrame({"source": ["openmeteo"]})):
            with patch("src.satellite_meteo.modis_aod_at_points", fake_modis):
                df = openmeteo.aod_at_points(points, "2024-01-01", "2024-01-01")

    assert df["source"].iloc[0] == "modis"


def test_aod_at_points_uses_openmeteo_without_token():
    points = pd.DataFrame({"point_id": ["p1"], "lat": [1.0], "lon": [2.0]})
    with patch.object(openmeteo, "daily_aod_at_points", return_value=pd.DataFrame({"source": ["openmeteo"]})) as mock_fn:
        df = openmeteo.aod_at_points(points, "2024-01-01", "2024-01-01")
    assert df["source"].iloc[0] == "openmeteo"
    mock_fn.assert_called_once()
```

- [ ] **Step 3: Run Open-Meteo tests**

Run: `pytest tests/test_openmeteo.py -v`
Expected: All existing tests plus the two new ones PASS.

- [ ] **Step 4: Commit**

```bash
git add src/satellite_meteo.py tests/test_openmeteo.py
git commit -m "feat: aod_at_points dispatcher with MODIS/Open-Meteo auto-selection"
```

---

## Task 8: Add full test coverage for `src/modis_lads_aod.py`

**Files:**
- Modify: `tests/test_modis_lads_aod.py`

- [ ] **Step 1: Add retry and missing-file tests**

```python
from unittest.mock import patch

import requests

from src.modis_lads_aod import _list_lads_files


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

    with patch("src.modis_lads_aod.requests.Session.get", side_effect=[bad_response, good_response]) as mock_get:
        # Patch raise_for_status so the first response does not immediately raise.
        for resp in [bad_response, good_response]:
            resp.raise_for_status = lambda: None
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
```

- [ ] **Step 2: Add a test for `modis_aod_at_points` with a mocked LAADS flow**

```python
from pathlib import Path

import pandas as pd

from src.modis_lads_aod import modis_aod_at_points


def test_modis_aod_at_points_with_token_and_mocked_hdf(monkeypatch, tmp_path):
    monkeypatch.setenv("LAADS_APP_TOKEN", "fake-token")

    points = pd.DataFrame({"point_id": ["p1"], "lat": [0.0], "lon": [0.0]})

    def fake_list(year, doy, h, v, token):
        return ["MCD19A2.A2024001.h00v00.061.2024001000000.hdf"]

    def fake_download(filename, year, doy, token, cache_dir=None):
        return Path("fake.hdf")

    def fake_extract(path, lat, lon, radius_m, qa_min):
        return {"mean": 0.42, "std": 0.05, "count": 5, "valid_fraction": 0.8}

    monkeypatch.setattr("src.modis_lads_aod._list_lads_files", fake_list)
    monkeypatch.setattr("src.modis_lads_aod._download_lads_file", fake_download)
    monkeypatch.setattr("src.modis_lads_aod._extract_mcd19a2_buffer", fake_extract)

    df = modis_aod_at_points(points, "2024-01-01", "2024-01-01")
    assert len(df) == 1
    assert df["aod_550_mean"].iloc[0] == 0.42
    assert df["aod_550_count"].iloc[0] == 5
```

- [ ] **Step 3: Run the new tests**

Run: `pytest tests/test_modis_lads_aod.py -v`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/test_modis_lads_aod.py
git commit -m "test: LAADS MODIS listing, download, fallback, and buffer stats"
```

---

## Task 9: Update optional dependencies

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add optional LAADS deps as comments**

Append to `requirements.txt`:

```text
# Optional: NASA LAADS MODIS MCD19A2 HDF ingestion
# pyhdf>=0.11
# pyproj>=3.0
```

- [ ] **Step 2: Commit**

```bash
git add requirements.txt
git commit -m "chore: document optional pyhdf/pyproj for LAADS MODIS"
```

---

## Task 10: Update notebook 02

**Files:**
- Modify: `notebooks/02_ingestion_satellite_meteo.ipynb`

- [ ] **Step 1: Add markdown cell before the AOD fetch cell**

Content:

```markdown
### MODIS MCD19A2 AOD via NASA LAADS (free)
Set the environment variable `LAADS_APP_TOKEN` before running this notebook to use free MODIS MAIAC AOD at ~1 km resolution with 3 km buffer statistics. If the token or `pyhdf` is unavailable, the cell automatically falls back to Open-Meteo/CAMS AOD.

```bash
export LAADS_APP_TOKEN="your-nasa-earthdata-app-token"
```
```

- [ ] **Step 2: Replace the AOD call**

Change:

```python
aod = daily_aod_at_points(stations, start, end)
```

To:

```python
from src.satellite_meteo import aod_at_points

aod = aod_at_points(stations, start, end, source="auto")
```

- [ ] **Step 3: Commit**

```bash
git add notebooks/02_ingestion_satellite_meteo.ipynb
git commit -m "docs(notebook): use aod_at_points dispatcher for MODIS/Open-Meteo"
```

---

## Task 11: Run full verification

**Files:**
- All modified files

- [ ] **Step 1: Run the full test suite**

Run: `python3 -m pytest tests/ -v`
Expected: 152+ tests PASS, 0 FAIL.

- [ ] **Step 2: Run import lint**

Run: `python3 -c "from src.modis_lads_aod import modis_aod_at_points; from src.satellite_meteo import aod_at_points; print('imports ok')"`
Expected: `imports ok`

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "feat: free NASA LAADS MODIS MCD19A2 AOD ingestion with Open-Meteo fallback"
```

---

## Spec coverage checklist

| Spec requirement | Plan task |
|---|---|
| Free NASA LAADS source for MCD19A2 | Tasks 3–5 |
| 3 km buffer statistics | Task 5 |
| Open-Meteo fallback when token/reader missing | Tasks 6, 7 |
| Optional dependencies (no hard requirement) | Tasks 2, 5, 9 |
| Constants in `configs/frozen_constants.yaml` | Task 1 |
| Dispatcher in `src/satellite_meteo.py` | Task 7 |
| Tests with mocked LAADS/HDF | Task 8 |
| Notebook update | Task 10 |
| Full test suite remains green | Task 11 |

## Placeholder scan

- No TBD/TODO/fill-in statements.
- Every step includes concrete file paths, code, and exact commands.
- Function signatures and column names are consistent across tasks.

## Type consistency notes

- `modis_aod_at_points` returns columns: `date_ist`, `aod_550_mean`, `aod_550_std`, `aod_550_count`, `aod_550_valid_fraction`, `point_id`, `lat`, `lon`.
- `aod_at_points(source="auto")` returns the same schema (Open-Meteo fallback returns `aod_550_mean`/`aod_550_count`; no `std`/`valid_fraction`).
