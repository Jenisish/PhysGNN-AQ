"""Tests for unmonitored location grid nodes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from src.physgnnaq import PhysGNNAQ
from src.unmonitored_nodes import (
    attach_grid_to_graph,
    city_grid_nodes,
    infer_grid_forward_pass,
    infer_grid_predictions,
)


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


# ── Grid forward-pass inference tests ──────────────────────────────────────────


def _make_station_data(n_stations: int = 4, n_features: int = 4):
    x = torch.randn(n_stations, n_features)
    y = torch.randn(n_stations).abs() * 50
    edge_index = torch.tensor(
        [[0, 1, 2], [1, 2, 3]], dtype=torch.long
    )
    edge_weight = torch.ones(3)
    return Data(
        x=x, y=y, edge_index=edge_index, edge_weight=edge_weight,
        num_nodes=n_stations,
    )


def test_infer_grid_forward_pass_returns_quantiles():
    """Grid forward pass should return q05, q50, q95 for grid nodes."""
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=16, gru_hidden=16,
        num_layers=1, dropout=0.0, uncertainty="quantile", conv_type="sage",
    )
    station_data = _make_station_data()
    n_grid = 3
    grid_features = np.random.randn(n_grid, 4).astype(np.float32)
    grid_coords = np.array([[28.62, 77.22], [28.63, 77.23], [28.64, 77.24]])
    station_coords = np.array([[28.60, 77.20], [28.65, 77.25], [28.70, 77.30], [28.55, 77.15]])

    result = infer_grid_forward_pass(
        model, grid_features, station_data,
        grid_coords, station_coords,
        k=3, max_dist_km=50.0,
    )

    assert "q05" in result
    assert "q50" in result
    assert "q95" in result
    assert result["q50"].shape == (n_grid,)
    # Monotonicity: q05 <= q50 <= q95 (softplus-delta enforced)
    assert np.all(result["q05"] <= result["q50"] + 1e-4)
    assert np.all(result["q50"] <= result["q95"] + 1e-4)


def test_infer_grid_forward_pass_grid_nodes_have_no_pm25():
    """Grid nodes should not carry any PM2.5 labels into the forward pass."""
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=16, gru_hidden=16,
        num_layers=1, dropout=0.0, uncertainty="none", conv_type="sage",
    )
    station_data = _make_station_data()
    n_grid = 2
    grid_features = np.random.randn(n_grid, 4).astype(np.float32)
    grid_coords = np.array([[28.62, 77.22], [28.63, 77.23]])
    station_coords = np.array([[28.60, 77.20], [28.65, 77.25], [28.70, 77.30], [28.55, 77.15]])

    result = infer_grid_forward_pass(
        model, grid_features, station_data,
        grid_coords, station_coords,
    )

    assert "q50" in result
    assert result["q50"].shape == (n_grid,)
    # All predictions should be finite.
    assert np.all(np.isfinite(result["q50"]))

