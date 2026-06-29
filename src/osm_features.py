from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from src.constants import load_constants
from src.utils import haversine_distance

"""Free OpenStreetMap static features for stations and grid nodes.

Uses ``osmnx`` to download road networks and land-use polygons within a buffer
around each point.  ``osmnx`` is an optional dependency; install it to use
this module.
"""


def _maybe_osmnx() -> Any:
    try:
        import osmnx as ox
        return ox
    except ImportError as exc:
        raise ImportError(
            "osm_features requires osmnx. Install: pip install osmnx>=1.6.0"
        ) from exc


def road_density_at_points(
    points: pd.DataFrame,
    buffer_meters: float | None = None,
    network_type: str = "drive",
) -> pd.DataFrame:
    """Return road density (km road per km²) in a buffer around each point.

    Parameters
    ----------
    points:
        DataFrame with ``lat``, ``lon`` and optionally ``point_id``.
    buffer_meters:
        Buffer radius.  Defaults to ``ingestion.osm_buffer_meters`` in config.
    network_type:
        OSMnx network type (drive, walk, bike, all).

    Returns
    -------
    Copy of ``points`` with added ``road_density_1km`` column.
    """
    ox = _maybe_osmnx()
    cfg = load_constants()
    if buffer_meters is None:
        buffer_meters = float(cfg["ingestion"]["osm_buffer_meters"])

    points = points.copy()
    densities: list[float] = []
    for _, row in points.iterrows():
        try:
            G = ox.graph.graph_from_point(
                (float(row["lat"]), float(row["lon"])),
                dist=buffer_meters,
                network_type=network_type,
                simplify=True,
                retain_all=True,
            )
            edges = ox.convert.graph_to_gdfs(G, nodes=False)
            road_km = edges["length"].sum() / 1000.0
            area_km2 = np.pi * (buffer_meters / 1000.0) ** 2
            densities.append(float(road_km / area_km2))
        except Exception:
            densities.append(0.0)
    points["road_density_1km"] = densities
    return points


def land_use_fractions_at_points(
    points: pd.DataFrame,
    buffer_meters: float | None = None,
) -> pd.DataFrame:
    """Return built-up / green / water fractions from OSM land-use tags.

    The fractions are approximate and sum to ≤1 (unclassified land is left
    implicit).  Columns added: ``lulc_built``, ``lulc_green``, ``lulc_water``.
    """
    ox = _maybe_osmnx()
    cfg = load_constants()
    if buffer_meters is None:
        buffer_meters = float(cfg["ingestion"]["osm_buffer_meters"])

    points = points.copy()
    built: list[float] = []
    green: list[float] = []
    water: list[float] = []

    for _, row in points.iterrows():
        try:
            north = row["lat"] + buffer_meters / 111000.0
            south = row["lat"] - buffer_meters / 111000.0
            east = row["lon"] + buffer_meters / (111000.0 * np.cos(np.deg2rad(row["lat"])))
            west = row["lon"] - buffer_meters / (111000.0 * np.cos(np.deg2rad(row["lat"])))
            tags = {
                "landuse": ["residential", "commercial", "industrial", "retail"],
                "leisure": ["park", "garden"],
                "natural": ["water", "wetland"],
            }
            gdf = ox.features.features_from_bbox(
                bbox=(north, south, east, west), tags=tags
            )
            if gdf.empty:
                built.append(0.0)
                green.append(0.0)
                water.append(0.0)
                continue
            gdf["area"] = gdf.to_crs(epsg=32643).area  # UTM 43N covers India
            total_area = np.pi * (buffer_meters ** 2)
            built_area = gdf[gdf["landuse"].notna()]["area"].sum()
            green_area = gdf[gdf["leisure"].notna()]["area"].sum()
            water_area = gdf[gdf["natural"].notna()]["area"].sum()
            built.append(min(float(built_area / total_area), 1.0))
            green.append(min(float(green_area / total_area), 1.0))
            water.append(min(float(water_area / total_area), 1.0))
        except Exception:
            built.append(0.0)
            green.append(0.0)
            water.append(0.0)

    points["lulc_built"] = built
    points["lulc_green"] = green
    points["lulc_water"] = water
    return points


def osm_features_at_points(
    points: pd.DataFrame,
    buffer_meters: float | None = None,
) -> pd.DataFrame:
    """Convenience wrapper: road density + land-use fractions."""
    points = road_density_at_points(points, buffer_meters=buffer_meters)
    points = land_use_fractions_at_points(points, buffer_meters=buffer_meters)
    return points
