from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

"""Free geospatial covariates for PhysGNN-AQ.

This module bundles optional, no-cost geospatial feature extraction:

* OpenStreetMap road density and land-use fractions.
* VIIRS nighttime-lights radiance sampling.
* GHSL built-up surface sampling.

All heavy optional dependencies (``osmnx``, ``rasterio``) are imported lazily so
the module can still be imported when they are not installed.
"""


# ── OpenStreetMap features ────────────────────────────────────────────────────


def _city_bbox(
    stations: pd.DataFrame, buffer_km: float = 5.0
) -> tuple[float, float, float, float]:
    """Return (north, south, east, west) around all stations with a buffer."""
    mean_lat = stations["lat"].mean()
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(mean_lat))
    dlat = buffer_km / km_per_deg_lat
    dlon = buffer_km / km_per_deg_lon
    return (
        stations["lat"].max() + dlat,
        stations["lat"].min() - dlat,
        stations["lon"].max() + dlon,
        stations["lon"].min() - dlon,
    )


def _download_drive_edges(
    north: float,
    south: float,
    east: float,
    west: float,
    network_type: str = "drive",
) -> gpd.GeoDataFrame | None:
    """Download drivable OSM edges inside a bounding box, projected to metres."""
    import osmnx as ox

    try:
        G = ox.graph_from_bbox(north, south, east, west, network_type=network_type, simplify=True)
        _nodes, edges = ox.graph_to_gdfs(G)
    except Exception as exc:  # noqa: BLE001
        print(
            f"OSM road download failed for bbox ({north:.3f},{south:.3f},{east:.3f},{west:.3f}): {exc}"
        )
        return None
    if edges.empty:
        return None
    edges = edges.to_crs(epsg=3857)  # metres
    edges["length_km"] = edges.geometry.length / 1000.0
    return edges


def _download_landuse_gdf(
    north: float,
    south: float,
    east: float,
    west: float,
) -> gpd.GeoDataFrame | None:
    """Download OSM land-use / natural / building polygons inside a bbox."""
    import osmnx as ox

    tags = {"landuse": True, "natural": True, "building": True}
    try:
        gdf = ox.features_from_bbox(north, south, east, west, tags=tags)
    except Exception as exc:  # noqa: BLE001
        print(f"OSM land-use download failed: {exc}")
        return None
    if gdf.empty:
        return None
    gdf = gdf.to_crs(epsg=3857)
    gdf["area_km2"] = gdf.geometry.area / 1e6
    return gdf


def _station_buffers(
    stations: pd.DataFrame,
    buffer_m: float,
) -> gpd.GeoDataFrame:
    """Return station points projected to metres with a metric buffer column."""
    gdf = gpd.GeoDataFrame(
        stations.copy(),
        geometry=gpd.points_from_xy(stations["lon"], stations["lat"]),
        crs="EPSG:4326",
    )
    gdf = gdf.to_crs(epsg=3857)
    gdf["buffer"] = gdf.geometry.buffer(buffer_m)
    return gdf


def _road_density(
    stations: pd.DataFrame,
    edges: gpd.GeoDataFrame,
    road_buffer_m: float = 1000.0,
) -> pd.Series:
    """Road length per km² within ``road_buffer_m`` of each station."""
    buffers = _station_buffers(stations, road_buffer_m)
    buffer_area_km2 = np.pi * (road_buffer_m / 1000.0) ** 2
    densities: list[float] = []
    for buf in buffers["buffer"]:
        clipped = edges[edges.intersects(buf)]
        if clipped.empty:
            densities.append(0.0)
            continue
        # Clip to the exact buffer so length is not overestimated.
        clipped = gpd.clip(clipped, buf)
        densities.append(float(clipped["length_km"].sum() / buffer_area_km2))
    return pd.Series(densities, index=stations.index)


def _landuse_fractions(
    stations: pd.DataFrame,
    landuse: gpd.GeoDataFrame,
    buffer_m: float = 1000.0,
) -> pd.DataFrame:
    """Compute built / green / water fractions within ``buffer_m`` of each station."""
    buffers = _station_buffers(stations, buffer_m)
    buffer_area_km2 = np.pi * (buffer_m / 1000.0) ** 2

    built: list[float] = []
    green: list[float] = []
    water: list[float] = []

    for _, row in buffers.iterrows():
        buf = row["buffer"]
        clipped = landuse[landuse.intersects(buf)]
        if clipped.empty:
            built.append(0.0)
            green.append(0.0)
            water.append(0.0)
            continue
        clipped = gpd.clip(clipped, buf)

        idx = clipped.index
        level_names = idx.names if isinstance(idx, pd.MultiIndex) else [idx.name]

        # Try to read common OSM tag columns from the index levels.
        is_built = pd.Series(False, index=idx)
        is_green = pd.Series(False, index=idx)
        is_water = pd.Series(False, index=idx)

        for level in level_names:
            vals = idx.get_level_values(level) if isinstance(idx, pd.MultiIndex) else idx
            if level == "building":
                is_built |= vals.notna()
            if level == "landuse":
                is_built |= vals.isin(["residential", "commercial", "industrial", "retail"])
                is_green |= vals.isin(["forest", "grass", "park", "meadow", "recreation_ground"])
            if level == "natural":
                is_green |= vals.isin(["grassland", "wood", "tree_row", "scrub"])
                is_water |= vals.isin(["water", "wetland", "bay"])

        b = float(clipped.loc[is_built, "area_km2"].sum()) / buffer_area_km2
        g = float(clipped.loc[is_green, "area_km2"].sum()) / buffer_area_km2
        w = float(clipped.loc[is_water, "area_km2"].sum()) / buffer_area_km2
        total = b + g + w
        if total > 1.0:
            b, g, w = b / total, g / total, w / total
        built.append(min(b, 1.0))
        green.append(min(g, 1.0))
        water.append(min(w, 1.0))

    return pd.DataFrame(
        {"lulc_built": built, "lulc_green": green, "lulc_water": water},
        index=stations.index,
    )


def download_osm_features(
    stations: pd.DataFrame,
    buffer_km: float = 5.0,
    road_buffer_m: int = 1000,
    landuse_buffer_m: int = 1000,
) -> pd.DataFrame:
    """Download OSM road density and land-use fractions for each station.

    Parameters
    ----------
    stations:
        DataFrame with columns ``city``, ``station_name``, ``lat``, ``lon``.
    buffer_km:
        Extra margin around the station cloud used to bound the OSM download.
    road_buffer_m:
        Radius around each station for road-density aggregation (m).
    landuse_buffer_m:
        Radius around each station for land-use aggregation (m).

    Returns
    -------
    DataFrame with one row per ``(city, station_name)`` and optional columns
    ``road_density_1km`` (km road / km²), ``lulc_built``, ``lulc_green``,
    ``lulc_water``.  ``lulc_*`` sum to ≤ 1 when all three are present.
    """
    required = {"city", "station_name", "lat", "lon"}
    missing = required - set(stations.columns)
    if missing:
        raise ValueError(f"stations missing columns: {sorted(missing)}")

    records: list[dict[str, Any]] = []
    for _, grp in stations.groupby("city", sort=False):
        north, south, east, west = _city_bbox(grp, buffer_km)

        edges = _download_drive_edges(north, south, east, west)
        landuse = _download_landuse_gdf(north, south, east, west)

        city_out = grp[["city", "station_name", "lat", "lon"]].copy()
        if edges is not None:
            city_out["road_density_1km"] = _road_density(grp, edges, road_buffer_m)
        if landuse is not None:
            lu = _landuse_fractions(grp, landuse, landuse_buffer_m)
            city_out = pd.concat([city_out, lu], axis=1)

        records.append(city_out)

    return pd.concat(records, ignore_index=True)


# ── VIIRS nighttime lights ────────────────────────────────────────────────────


DEFAULT_TILE_NAME = "VNL_v2_npp_2023_global_vcmcfg_c202101211500.average_masked.tif"


def _get_token() -> str:
    token = os.environ.get("LAADS_TOKEN") or os.environ.get("EARTHDATA_TOKEN")
    if not token:
        raise EnvironmentError(
            "VIIRS download requires LAADS_TOKEN or EARTHDATA_TOKEN. "
            "Get one at https://ladsweb.modaps.eosdis.nasa.gov/profile/"
        )
    return token


def download_viirs_vnl_tile(
    url: str | None = None,
    output_dir: str | os.PathLike = "data/raw/viirs",
    token: str | None = None,
) -> Path:
    """Download a VIIRS VNL GeoTIFF from ``url`` to ``output_dir``.

    If ``url`` is ``None`` a default LAADS-style URL is used; this may need to
    be updated when LAADS changes its path layout.  ``token`` defaults to the
    ``LAADS_TOKEN``/``EARTHDATA_TOKEN`` environment variable.
    """
    if url is None:
        url = (
            "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/5000/"
            f"VNL_v2_npp_2023_global_vcmcfg_c202101211500/{DEFAULT_TILE_NAME}"
        )
    if token is None:
        token = _get_token()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    local = output_dir / Path(url).name
    if local.exists():
        return local

    headers = {"Authorization": f"Bearer {token}"}
    with requests.get(url, headers=headers, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(local, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    return local


def sample_viirs_at_stations(
    tiff_path: str | os.PathLike,
    stations: pd.DataFrame,
    band: int = 1,
) -> pd.DataFrame:
    """Sample nightlight radiance at station coordinates."""
    import rasterio

    coords = [(lon, lat) for lon, lat in zip(stations["lon"], stations["lat"])]
    with rasterio.open(tiff_path) as src:
        values = np.array([float(sample[0]) for sample in src.sample(coords, indexes=band)])
    out = stations[["city", "station_name", "lat", "lon"]].copy()
    out["nightlight"] = values
    # Common no-data sentinel values for VIIRS VNL.
    out["nightlight"] = out["nightlight"].replace({-999.0: np.nan, -1.0: np.nan, 65535.0: np.nan})
    out["nightlight"] = out["nightlight"].where(out["nightlight"] >= 0)
    return out


# ── GHSL built-up surface ─────────────────────────────────────────────────────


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
    output_dir.mkdir(parents=True, exist_ok=True)

    # If a GeoTIFF is already present, use it (avoids re-downloading a corrupt zip).
    existing_tifs = list(output_dir.glob("*.tif"))
    if existing_tifs:
        return existing_tifs[0]

    zip_path = output_dir / Path(BUILT_UP_URL).name
    _download(BUILT_UP_URL, zip_path)

    # Validate the archive; remove and retry once if it is corrupt.
    try:
        with zipfile.ZipFile(zip_path):
            pass
    except zipfile.BadZipFile:
        zip_path.unlink(missing_ok=True)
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
    tif_path = ensure_built_up_raster(cache_dir)
    return ghsl_at_points(points, tif_path)
