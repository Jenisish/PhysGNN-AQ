from __future__ import annotations

from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Polygon

from src.geospatial_features import (
    download_osm_features,
    download_viirs_vnl_tile,
    ghsl_at_points,
    sample_viirs_at_stations,
)


def _mock_edges() -> gpd.GeoDataFrame:
    geom = LineString([(0, 0), (1000, 0)])
    edges = gpd.GeoDataFrame(
        {"length_km": [1.0]},
        geometry=[geom],
        crs="EPSG:3857",
    )
    return edges


def _mock_landuse() -> gpd.GeoDataFrame:
    # Use a MultiIndex with building level so is_built triggers.
    idx = pd.MultiIndex.from_tuples([("yes",)], names=["building"])
    geom = Polygon([(0, 0), (500, 0), (500, 500), (0, 500)])
    gdf = gpd.GeoDataFrame(
        {"area_km2": [0.25]},
        geometry=[geom],
        index=idx,
        crs="EPSG:3857",
    )
    return gdf


def test_download_osm_features_returns_expected_columns():
    stations = pd.DataFrame({
        "city": ["TestCity"],
        "station_name": ["TC001"],
        "lat": [0.0],
        "lon": [0.0],
    })

    with patch("osmnx.graph_from_bbox", return_value=MagicMock()) as mock_graph, \
         patch("osmnx.graph_to_gdfs", return_value=(MagicMock(), _mock_edges())), \
         patch("osmnx.features_from_bbox", return_value=_mock_landuse()):
        # graph_from_bbox receives separate north/south/east/west args.
        mock_graph.side_effect = lambda n, s, e, w, **kwargs: MagicMock()
        out = download_osm_features(stations)

    expected = {"city", "station_name", "lat", "lon", "road_density_1km", "lulc_built", "lulc_green", "lulc_water"}
    assert expected.issubset(set(out.columns))
    assert len(out) == 1
    assert out["road_density_1km"].iloc[0] > 0
    assert out["lulc_built"].iloc[0] > 0


def test_download_osm_features_continues_when_road_download_fails():
    stations = pd.DataFrame({
        "city": ["TestCity"],
        "station_name": ["TC001"],
        "lat": [0.0],
        "lon": [0.0],
    })

    with patch("osmnx.graph_from_bbox", side_effect=RuntimeError("overpass")), \
         patch("osmnx.features_from_bbox", return_value=_mock_landuse()):
        out = download_osm_features(stations)

    assert "road_density_1km" not in out.columns
    assert "lulc_built" in out.columns


def test_bbox_buffer_increases_bounds():
    from src.geospatial_features import _city_bbox

    stations = pd.DataFrame({
        "lat": [10.0, 11.0],
        "lon": [70.0, 71.0],
    })
    n, s, e, w = _city_bbox(stations, buffer_km=10.0)
    assert n > 11.0 and s < 10.0
    assert e > 71.0 and w < 70.0


def test_sample_viirs_at_stations():
    stations = pd.DataFrame({
        "city": ["Delhi"],
        "station_name": ["DL001"],
        "lat": [28.61],
        "lon": [77.21],
    })
    mock_src = MagicMock()
    mock_src.__enter__.return_value = mock_src
    mock_src.sample.return_value = [[12.3]]
    with patch("rasterio.open", return_value=mock_src):
        out = sample_viirs_at_stations("dummy.tif", stations)
    assert out["nightlight"].iloc[0] == 12.3


def test_sample_viirs_masks_nodata():
    stations = pd.DataFrame({
        "city": ["Delhi"],
        "station_name": ["DL001"],
        "lat": [28.61],
        "lon": [77.21],
    })
    mock_src = MagicMock()
    mock_src.__enter__.return_value = mock_src
    mock_src.sample.return_value = [[-999.0]]
    with patch("rasterio.open", return_value=mock_src):
        out = sample_viirs_at_stations("dummy.tif", stations)
    assert np.isnan(out["nightlight"].iloc[0])


def test_download_viirs_vnl_tile_uses_existing_file(tmp_path):
    target = tmp_path / "VNL_v2_npp_2023_global_vcmcfg_c202101211500.average_masked.tif"
    target.write_text("exists")
    out = download_viirs_vnl_tile(output_dir=tmp_path, token="dummy")
    assert out == target


def test_ghsl_at_points_samples_raster():
    points = pd.DataFrame({
        "point_id": ["P1"],
        "lat": [28.0],
        "lon": [77.0],
    })
    mock_src = MagicMock()
    mock_src.__enter__.return_value = mock_src
    mock_gen = MagicMock()
    mock_gen.__iter__.return_value = iter([[42.0]])
    with patch("rasterio.open", return_value=mock_src), \
         patch("rasterio.sample.sample_gen", return_value=mock_gen):
        out = ghsl_at_points(points, "dummy.tif")
    assert out["built_up_m2"].iloc[0] == 42.0
