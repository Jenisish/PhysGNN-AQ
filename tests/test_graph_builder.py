"""Tests for static spatial graph construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.st_gnn_data import build_graph
from src.utils import haversine_distance


def _make_points() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_name": ["S1", "S2", "S3", "S4"],
            "lat": [28.61, 28.65, 28.70, 19.08],
            "lon": [77.21, 77.32, 77.18, 72.88],
            "city": ["Delhi", "Delhi", "Delhi", "Mumbai"],
        }
    )


def test_haversine_distance_vectorized():
    lat1 = np.array([28.61, 19.08])
    lon1 = np.array([77.21, 72.88])
    lat2 = np.array([28.65, 28.70])
    lon2 = np.array([77.32, 77.18])
    dist = haversine_distance(lat1, lon1, lat2, lon2)
    assert dist.shape == (2,)
    assert dist[0] > 0
    assert dist[1] > 0


def test_build_graph_returns_valid_undirected_edge_index():
    points = _make_points()
    graph = build_graph(points, k=2, max_dist_km=50.0)

    edge_index = graph["edge_index"]
    assert isinstance(edge_index, torch.Tensor)
    assert edge_index.dtype == torch.long
    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] > 0

    # Undirected: every edge has a reverse.
    edge_set = {tuple(edge_index[:, i].tolist()) for i in range(edge_index.shape[1])}
    for u, v in edge_set:
        assert (v, u) in edge_set


def test_build_graph_no_self_loops():
    points = _make_points()
    graph = build_graph(points, k=2, max_dist_km=50.0)
    edge_index = graph["edge_index"]
    for i in range(edge_index.shape[1]):
        u, v = edge_index[:, i].tolist()
        assert u != v


def test_build_graph_edge_weights_in_zero_one():
    points = _make_points()
    graph = build_graph(points, k=2, max_dist_km=50.0)
    weights = graph["edge_weight"]
    assert isinstance(weights, torch.Tensor)
    assert weights.dtype == torch.float
    assert weights.numel() == graph["edge_index"].shape[1]
    assert torch.all(weights > 0)
    assert torch.all(weights <= 1.0)


def test_build_graph_isolated_far_away_station_has_no_edges():
    points = _make_points()
    graph = build_graph(points, k=5, max_dist_km=10.0)
    node_index = graph["node_index"]
    mumbai_id = node_index["S4"]

    edge_index = graph["edge_index"]
    for i in range(edge_index.shape[1]):
        u, v = edge_index[:, i].tolist()
        assert mumbai_id not in {u, v}


def test_build_graph_empty_when_all_stations_far():
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S2"],
            "lat": [28.61, 19.08],
            "lon": [77.21, 72.88],
            "city": ["Delhi", "Mumbai"],
        }
    )
    graph = build_graph(points, k=1, max_dist_km=10.0)
    assert graph["edge_index"].shape[1] == 0
    assert graph["edge_weight"].numel() == 0
    assert graph["edge_attr"].numel() == 0


def test_build_graph_raises_on_missing_columns():
    points = pd.DataFrame({"lat": [28.61], "lon": [77.21]})
    with pytest.raises(KeyError):
        build_graph(points, k=1, max_dist_km=50.0)


def test_haversine_exact_known_distance():
    # 1 degree of longitude at the equator.
    dist = haversine_distance(0.0, 0.0, 0.0, 1.0)
    assert dist == pytest.approx(111.19492664455873, rel=1e-9)


def test_build_graph_deduplicates_station_names():
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S1", "S2"],
            "lat": [28.61, 28.62, 19.08],
            "lon": [77.21, 77.21, 72.88],
            "city": ["Delhi", "Delhi", "Mumbai"],
        }
    )
    graph = build_graph(points, k=1, max_dist_km=1e6)
    assert len(graph["node_index"]) == 2
    assert graph["pos"].shape[0] == 2
    s1_id = graph["node_index"]["S1"]
    assert graph["pos"][s1_id, 0].item() == pytest.approx(28.61)


def test_build_graph_sigma_zero_fallback():
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S2", "S3"],
            "lat": [28.61, 28.61, 28.61],
            "lon": [77.21, 77.21, 77.21],
            "city": ["Delhi", "Delhi", "Delhi"],
        }
    )
    graph = build_graph(points, k=2, max_dist_km=1e6)
    weights = graph["edge_weight"]
    assert weights.numel() > 0
    assert torch.allclose(weights, torch.ones_like(weights))
