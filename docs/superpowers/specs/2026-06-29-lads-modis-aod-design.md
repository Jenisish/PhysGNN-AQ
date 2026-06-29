# Free MODIS MCD19A2 AOD Ingestion — Design

## Goal
Replace the rejected Google Earth Engine dependency with a **free** MODIS MAIAC MCD19A2 AOD source at native ~1 km resolution, producing 3 km buffer statistics per station/day. The new code must be optional, testable, and degrade gracefully to the existing Open-Meteo/CAMS AOD source when the NASA token or HDF reader is unavailable.

## Context
The codebase currently ingests AOD only through the free Open-Meteo air-quality API, which serves CAMS global AOD at ~0.4° (~44 km). The user explicitly rejected GEE; the publication-ready pipeline needs a higher-resolution, freely available MODIS AOD alternative.

## Chosen approach
**NASA LAADS DAAC HTTPS archive + optional `pyhdf` reader, with Open-Meteo fallback.**

### Why this approach
- LAADS DAAC distributes MODIS MCD19A2 (MAIAC AOD at 1 km) freely to anyone with a NASA Earthdata login and application token.
- The archive is reachable as plain HTTPS JSON listings + direct file downloads; no GEE, no paid service.
- `pyhdf` is the standard lightweight reader for HDF4-EOS MODIS products.
- If the token/reader is missing, the pipeline still runs with Open-Meteo/CAMS AOD, so CI and demo runs do not break.

### Alternatives considered
1. **AppEARS point/area extraction** — free and avoids tiling logic, but it is task-based (async), slower, and harder to unit-test.
2. **Open-Meteo CAMS only** — already free and implemented, but native resolution is too coarse for a credible 3 km buffer claim.

## Architecture

```
points (lat, lon, station_name, city)
    │
    ▼
modis_aod_at_points() ──► discovers MODIS tiles (h,v)
    │
    ▼
list_lads_files(product, year, doy, tile_h, tile_v)
    │
    ▼
download_lads_file(url, local_cache)
    │
    ▼
extract_mcd19a2_buffer(hdf_path, point, radius_m=3000)
    │
    ▼
daily per-point DataFrame with
    modis_aod_550_mean, modis_aod_550_std,
    modis_aod_550_count, modis_aod_550_valid_fraction
    │
    ▼
merge into feature matrix as aod_550_mean (with alias/config)
```

## Components

### `src/modis_lads_aod.py` (new)
| Function | Purpose |
|---|---|
| `modis_aod_at_points(points, start, end, buffer_m=3000, fallback=True)` | Public entry point. Returns daily AOD buffer stats per point. |
| `_latlon_to_modis_tile(lat, lon)` | Converts WGS84 to MODIS sinusoidal tile index (h, v). |
| `_list_lads_files(product, year, doy, tile_h, tile_v, token)` | Queries `https://ladsweb.modaps.eosdis.nasa.gov/api/v2/content/archives/allData/61/{product}/{year}/{doy}` for files matching the tile. |
| `_download_lads_file(url, dest, token, session)` | Streams HDF to `data/raw/lads_mcd19a2/` with `Authorization: Bearer <token>`. |
| `_extract_mcd19a2_buffer(hdf_path, lat, lon, radius_m, qa_min)` | Reads `Optical_Depth_055`, applies scale/offset/fill/QA, computes buffer mean/std/count. |
| `_mcd19a2_to_dataframe(...)` | Aggregates extracted values per point/day. |

### `src/satellite_meteo.py` (modify)
- Add a thin dispatcher `aod_at_points(source="auto", ...)` that calls `modis_aod_at_points` when a token is configured, otherwise `daily_aod_at_points` (Open-Meteo).
- Preserve existing Open-Meteo path and tests.

### `configs/frozen_constants.yaml` (modify)
Add under `ingestion`:
```yaml
lads_modis:
  product: MCD19A2
  collection: "61"
  base_url: "https://ladsweb.modaps.eosdis.nasa.gov"
  archive_url: "https://ladsweb.modaps.eosdis.nasa.gov/api/v2/content/archives/allData"
  buffer_meters: 3000
  qa_min: 2          # accept QA >= 2 (good/very good)
  cache_dir: "data/raw/lads_mcd19a2"
```

### `requirements.txt` (modify)
Add as optional/commented lines:
```text
# For NASA LAADS MODIS MCD19A2 HDF ingestion
# pyhdf>=0.11
# pyproj>=3.0
```

### Notebooks
- Update `02_ingestion_satellite_meteo.ipynb` to call `aod_at_points(source="auto")` and document the LAADS token setup.

## Data flow
1. Caller supplies a GeoDataFrame/DataFrame of points with `lat`, `lon`, `station_name`, `city`.
2. For each point, compute its MODIS tile once.
3. For each date in the requested range, determine required `(year, doy, tile_h, tile_v)` tuples.
4. List LAADS archive for each tuple; if no file, return NaN for that tile/day.
5. Download missing HDF files to local cache (skip if present, verify size).
6. For each point/day with a tile file, extract the 3 km buffer and record QA-valid fraction.
7. Return a tidy DataFrame keyed by `(point_id/station_name, city, date_ist)`.

## Error handling and fallback
- Missing `LAADS_APP_TOKEN`: log warning and, if `fallback=True`, call Open-Meteo path.
- Missing `pyhdf`/`pyproj`: same fallback.
- HTTP 4xx/5xx from LAADS: retry with backoff (3 attempts); on failure, NaN for that tile/day.
- No valid pixels in buffer: NaN with `count=0`.
- QA filtering: discard pixels with QA below `qa_min`; report valid fraction.

## Testing strategy
- Mock LAADS JSON listing and a synthetic HDF4 file in `tests/test_modis_lads_aod.py`.
- Test tile mapping for known locations (Delhi, Mumbai, Pune).
- Test 3 km buffer statistics against a synthetic sinusoidal grid.
- Test fallback path when token/HDF reader is absent.
- Run full suite: `python3 -m pytest tests/ -v` must remain green.

## Dependencies
- New optional runtime deps: `pyhdf`, `pyproj`.
- No new required deps; the module must import lazily and fall back gracefully.

## Success criteria
- `src/modis_lads_aod.py` exists and is fully documented.
- `aod_at_points` returns AOD buffer stats for configured cities when `LAADS_APP_TOKEN` is set.
- When token/reader is missing, the pipeline silently uses Open-Meteo/CAMS AOD and tests still pass.
- At least one new unit test covers tile mapping and buffer extraction.
- `pytest tests/ -v` passes (currently 152/152).
