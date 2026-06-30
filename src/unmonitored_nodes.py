from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import load_constants

"""Build prediction nodes for unmonitored locations.

The thesis title refers to high-resolution city maps.  Stations are the
labelled nodes used for training and validation, but actual inference at
unmonitored locations requires a regular grid (or road/land-use centroids) that
carries satellite, weather and static features but **no historical PM2.5**.
"""


def _km_to_latlon_delta(km: float, lat: float) -> tuple[float, float]:
    """Approximate degrees corresponding to ``km`` at latitude ``lat``."""
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.deg2rad(lat))
    return km / km_per_deg_lat, km / km_per_deg_lon


def city_grid_nodes(
    city: str,
    resolution_km: float = 1.0,
    buffer_km: float = 0.0,
) -> pd.DataFrame:
    """Return a regular lat/lon grid over a city bounding box.

    Parameters
    ----------
    city:
        City name.  Must be present in ``frozen_constants.yaml``
        ``openaq.city_bboxes``.
    resolution_km:
        Grid spacing in kilometres.  Default 1 km.
    buffer_km:
        Optional buffer added around the bounding box.

    Returns
    -------
    DataFrame with columns ``node_id``, ``lat``, ``lon``, ``city``.
    """
    cfg = load_constants()
    bboxes = cfg["openaq"]["city_bboxes"]
    if city not in bboxes:
        raise ValueError(f"No bounding box for city '{city}'")

    lon_min, lat_min, lon_max, lat_max = bboxes[city]
    center_lat = (lat_min + lat_max) / 2.0
    dlat, dlon = _km_to_latlon_delta(resolution_km, center_lat)
    db_lat, db_lon = _km_to_latlon_delta(buffer_km, center_lat)

    lats = np.arange(lat_min - db_lat, lat_max + db_lat + 1e-9, dlat)
    lons = np.arange(lon_min - db_lon, lon_max + db_lon + 1e-9, dlon)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    df = pd.DataFrame(
        {
            "node_id": [f"{city}_{i:05d}" for i in range(lon_grid.size)],
            "lat": lat_grid.ravel(),
            "lon": lon_grid.ravel(),
            "city": city,
        }
    )
    return df


def attach_grid_to_graph(
    grid_df: pd.DataFrame,
    station_points: pd.DataFrame,
    k: int = 5,
    max_dist_km: float = 100.0,
) -> pd.DataFrame:
    """Attach grid nodes to the nearest station-based graph nodes.

    Returns ``grid_df`` with an additional ``nearest_station_name`` column.
    This is used to assign features to grid nodes at inference time: a grid
    cell receives the same weather/AOD snapshot as its nearest station, but
    keeps its own static (lat/lon, land-use, distance-to-center) features.
    """
    from src.utils import haversine_distance

    if station_points.empty:
        raise ValueError("station_points must not be empty")

    grid_df = grid_df.copy()
    nearest_station: list[str] = []
    for _, row in grid_df.iterrows():
        dist = haversine_distance(
            row["lat"], row["lon"],
            station_points["lat"].values, station_points["lon"].values,
        )
        within = dist <= max_dist_km
        if not within.any():
            nearest_station.append(None)
            continue
        idx = np.argsort(dist[within])[: min(k, within.sum())]
        nearest_station.append(station_points.iloc[idx[0]]["station_name"])
    grid_df["nearest_station_name"] = nearest_station
    return grid_df


def infer_grid_predictions(
    grid_df: pd.DataFrame,
    station_predictions: pd.DataFrame,
    nearest_station_col: str = "nearest_station_name",
    station_col: str = "station_name",
) -> pd.DataFrame:
    """Assign station predictions to grid nodes via nearest-station lookup.

    This is a fast baseline mapping.  A more rigorous map uses the full model
    forward pass on a graph that includes grid nodes; this function provides a
    first-order surface for manuscript figures.
    """
    pred_cols = [c for c in station_predictions.columns if c.startswith(("q", "pred"))]
    keep = [station_col, "date_ist"] + pred_cols
    merged = grid_df.merge(
        station_predictions[keep],
        left_on=nearest_station_col,
        right_on=station_col,
        how="left",
    )
    return merged.drop(columns=[station_col])


def infer_grid_forward_pass(
    model: object,
    grid_features: np.ndarray,
    station_data: object,
    grid_coords: np.ndarray,
    station_coords: np.ndarray,
    k: int = 5,
    max_dist_km: float = 100.0,
    device: object | None = None,
) -> dict[str, np.ndarray]:
    """Run the model forward pass with grid nodes added to the station graph.

    Augments the station graph with grid nodes as new unlabeled nodes,
    then runs a single forward pass. GraphSAGE handles the unseen nodes
    inductively.

    Parameters
    ----------
    model:
        Trained PhysGNNAQ model.
    grid_features:
        Feature matrix for grid nodes ``[G, F]``.
    station_data:
        PyG ``Data`` object for a single snapshot (with station features,
        edges, and masks).
    grid_coords:
        Grid node coordinates ``[G, 2]`` as ``[lat, lon]``.
    station_coords:
        Station coordinates ``[S, 2]`` as ``[lat, lon]``.
    k:
        Number of nearest station neighbors per grid node.
    max_dist_km:
        Maximum distance for grid→station edges.
    device:
        Computation device.

    Returns
    -------
    dict with ``q05``, ``q50``, ``q95`` arrays of shape ``[G]`` for grid nodes.
    """
    import torch
    from torch_geometric.data import Data

    from src.utils import haversine_distance

    if device is None:
        device = torch.device("cpu")

    n_stations = station_data.x.shape[0]
    n_grid = grid_features.shape[0]
    n_total = n_stations + n_grid

    # Build augmented feature matrix.
    grid_x = torch.tensor(grid_features, dtype=torch.float32)
    aug_x = torch.cat([station_data.x, grid_x], dim=0)

    # Build grid→station edges.
    src_list: list[int] = []
    dst_list: list[int] = []
    weight_list: list[float] = []

    for g in range(n_grid):
        dists = np.array([
            haversine_distance(
                grid_coords[g, 0], grid_coords[g, 1],
                station_coords[s, 0], station_coords[s, 1],
            )
            for s in range(len(station_coords))
        ])
        within = dists <= max_dist_km
        if not within.any():
            continue
        valid_idx = np.where(within)[0]
        k_actual = min(k, len(valid_idx))
        nearest = valid_idx[np.argsort(dists[valid_idx])[:k_actual]]
        for s_idx in nearest:
            sigma = 35.0  # Gaussian kernel bandwidth (km)
            w = float(np.exp(-(dists[s_idx] ** 2) / (2 * sigma ** 2)))
            # Bidirectional: station→grid and grid→station.
            grid_global_idx = n_stations + g
            src_list.extend([int(s_idx), grid_global_idx])
            dst_list.extend([grid_global_idx, int(s_idx)])
            weight_list.extend([w, w])

    # Augment edges.
    if src_list:
        new_edges = torch.tensor([src_list, dst_list], dtype=torch.long)
        new_weights = torch.tensor(weight_list, dtype=torch.float32)
        aug_edge_index = torch.cat([station_data.edge_index, new_edges], dim=1)
        aug_edge_weight = torch.cat([station_data.edge_weight, new_weights], dim=0)
    else:
        aug_edge_index = station_data.edge_index
        aug_edge_weight = station_data.edge_weight

    aug_data = Data(
        x=aug_x,
        edge_index=aug_edge_index,
        edge_weight=aug_edge_weight,
        num_nodes=n_total,
    )
    aug_data = aug_data.to(device)

    model.eval()
    model.to(device)
    with torch.no_grad():
        out = model(aug_data.x, aug_data.edge_index, aug_data.edge_weight)

    # Extract grid-node predictions.
    grid_out = out[n_stations:].cpu().numpy()

    result: dict[str, np.ndarray] = {}
    if grid_out.ndim == 2 and grid_out.shape[1] >= 3:
        result["q05"] = grid_out[:, 0]
        result["q50"] = grid_out[:, 1]
        result["q95"] = grid_out[:, 2]
    elif grid_out.ndim == 2 and grid_out.shape[1] == 1:
        result["q50"] = grid_out[:, 0]
    else:
        result["q50"] = grid_out.ravel()

    return result

