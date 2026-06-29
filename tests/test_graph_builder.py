"""Tests for static spatial graph construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.st_gnn_data import build_graph, build_wind_weighted_graph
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


def test_build_graph_uses_squared_exponential_kernel():
    """Edge weights follow exp(-d^2 / (2 sigma^2)), not exp(-d/sigma)."""
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S2"],
            "lat": [28.61, 28.65],
            "lon": [77.21, 77.21],
            "city": ["Delhi", "Delhi"],
        }
    )
    sigma = 35.0
    graph = build_graph(points, k=1, max_dist_km=1e6, sigma_km=sigma, undirected=False)
    dist = graph["edge_attr"][0].item()
    expected = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    assert graph["edge_weight"][0].item() == pytest.approx(expected, rel=1e-5)


def test_build_graph_row_normalization_sums_to_one():
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S2", "S3"],
            "lat": [28.61, 28.65, 28.70],
            "lon": [77.21, 77.21, 77.21],
            "city": ["Delhi", "Delhi", "Delhi"],
        }
    )
    graph = build_graph(points, k=2, max_dist_km=1e6, row_normalize=True, undirected=False)
    edge_index = graph["edge_index"]
    edge_weight = graph["edge_weight"]
    for node in range(3):
        incoming = edge_weight[edge_index[1] == node]
        if incoming.numel() > 0:
            assert incoming.sum().item() == pytest.approx(1.0, rel=1e-5)


def test_build_graph_can_be_directed():
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S2", "S3"],
            "lat": [28.61, 28.65, 28.69],
            "lon": [77.21, 77.21, 77.21],
            "city": ["Delhi", "Delhi", "Delhi"],
        }
    )
    directed = build_graph(points, k=1, max_dist_km=1e6, undirected=False)
    undirected = build_graph(points, k=1, max_dist_km=1e6, undirected=True)
    # Directed k=1 graph and undirected duplicated graph must differ.
    assert directed["edge_index"].shape[1] != undirected["edge_index"].shape[1]


def test_build_wind_weighted_graph_boosts_downwind_edges():
    """Wind from S1 toward S2 should boost the S1 -> S2 edge weight."""
    points = pd.DataFrame(
        {
            "station_name": ["S1", "S2", "S3"],
            "lat": [28.61, 28.65, 28.69],
            "lon": [77.21, 77.21, 77.21],
            "city": ["Delhi", "Delhi", "Delhi"],
        }
    )
    # Wind at every node blows from S1 toward S3 (positive lat direction).
    wind_u = np.array([0.0, 0.0, 0.0])
    wind_v = np.array([0.0, 0.0, 1.0])
    graph = build_wind_weighted_graph(
        points, wind_u, wind_v, k=2, max_dist_km=1e6, sigma_km=35.0, wind_align_alpha=0.75
    )
    src = graph["edge_index"][0].numpy()
    dst = graph["edge_index"][1].numpy()
    # Find an edge where wind at dst clearly blows from src toward dst (lat increase).
    boosted = []
    for s, d, w, align in zip(src, dst, graph["edge_weight"].numpy(), graph["wind_align"].numpy()):
        if d > s and align > 0.5:
            boosted.append((s, d, w))
    assert len(boosted) > 0
    # The boosted weight must exceed the pure Gaussian kernel for that distance.
    for s, d, w in boosted:
        dist = graph["edge_attr"][(src == s) & (dst == d)].item()
        base = np.exp(-(dist ** 2) / (2.0 * 35.0 ** 2))
        assert w > base * 1.01
