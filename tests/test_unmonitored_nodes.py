"""Tests for unmonitored location grid nodes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.unmonitored_nodes import city_grid_nodes, attach_grid_to_graph, infer_grid_predictions


def test_city_grid_nodes_returns_expected_columns():
    df = city_grid_nodes("Delhi", resolution_km=5.0)
    assert set(df.columns) >= {"node_id", "lat", "lon", "city"}
    assert df["city"].unique().tolist() == ["Delhi"]
    assert len(df) > 0


def test_city_grid_nodes_raises_for_unknown_city():
    with pytest.raises(ValueError):
        city_grid_nodes("Atlantis")


def test_attach_grid_to_graph_finds_nearest_station():
    grid = pd.DataFrame(
        {
            "node_id": ["G1"],
            "lat": [28.61],
            "lon": [77.21],
            "city": ["Delhi"],
        }
    )
    stations = pd.DataFrame(
        {
            "station_name": ["S1", "S2"],
            "lat": [28.60, 19.0],
            "lon": [77.20, 72.0],
        }
    )
    out = attach_grid_to_graph(grid, stations, k=1, max_dist_km=50.0)
    assert out["nearest_station_name"].iloc[0] == "S1"


def test_infer_grid_predictions_assigns_station_quantiles():
    grid = pd.DataFrame(
        {
            "node_id": ["G1"],
            "lat": [28.61],
            "lon": [77.21],
            "city": ["Delhi"],
            "nearest_station_name": ["S1"],
        }
    )
    preds = pd.DataFrame(
        {
            "station_name": ["S1"],
            "date_ist": [pd.to_datetime("2024-01-01").date()],
            "q05": [100.0],
            "q50": [150.0],
            "q95": [200.0],
        }
    )
    out = infer_grid_predictions(grid, preds)
    assert out["q50"].iloc[0] == 150.0
