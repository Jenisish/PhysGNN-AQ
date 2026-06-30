from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from torch_geometric.data import Data

from src.constants import load_constants
from src.utils import haversine_matrix

"""ST-GNN graph construction, dataset builders, losses and training loops for PhysGNN-AQ."""





def build_graph(
    points: pd.DataFrame,
    k: int,
    max_dist_km: float,
    sigma_km: float | None = None,
    undirected: bool | None = None,
    row_normalize: bool | None = None,
) -> dict:
    """Build a static k-NN spatial graph over stations.

    Edge weights use the thesis Gaussian kernel
    ``exp(-dist^2 / (2 * sigma^2))`` with ``sigma=35 km`` by default.  The
    graph can be forced undirected or left directed, and can be row-normalised
    so each target node's incoming weights sum to one.

    Parameters
    ----------
    points:
        DataFrame with columns ``station_name``, ``lat``, ``lon``.  ``city`` is
        optional and is retained only for downstream grouping.
    k:
        Number of nearest neighbours to consider per station.
    max_dist_km:
        Maximum allowed edge length.  Neighbours farther than this are
        discarded, so isolated stations can have fewer than ``k`` edges or
        none at all.
    sigma_km:
        Length scale for the Gaussian kernel.  Defaults to the value in
        ``frozen_constants.yaml`` (``graph.sigma_km``) or 35.0 if absent.
    undirected:
        If ``True`` every edge is stored in both directions.  Defaults to the
        value in ``frozen_constants.yaml`` (``graph.undirected``) or ``True``.
    row_normalize:
        If ``True`` incoming edge weights for each node sum to one.  Defaults
        to the value in ``frozen_constants.yaml`` (``graph.row_normalize``) or
        ``False``.

    Returns
    -------
    dict with keys:
        - ``edge_index``: ``torch.LongTensor`` of shape ``[2, n_edges]``.
        - ``edge_weight``: ``torch.FloatTensor`` of shape ``[n_edges]`` using
          ``exp(-dist^2 / (2 * sigma^2))``; empty if there are no edges.
        - ``edge_attr``: ``torch.FloatTensor`` of edge distances in km.
        - ``node_index``: mapping from ``station_name`` to integer node id.
        - ``pos``: ``torch.FloatTensor`` of lat/lon for each node.
    """
    cfg = load_constants()
    cfg_graph = cfg.get("graph", {})
    if sigma_km is None:
        sigma_km = float(cfg_graph.get("sigma_km", 35.0))
    if undirected is None:
        undirected = bool(cfg_graph.get("undirected", True))
    if row_normalize is None:
        row_normalize = bool(cfg_graph.get("row_normalize", False))

    required = {"station_name", "lat", "lon"}
    missing = required - set(points.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    unique = points.drop_duplicates(subset="station_name").reset_index(drop=True)
    node_index = {name: i for i, name in enumerate(unique["station_name"])}
    n_nodes = len(node_index)

    lat = unique["lat"].to_numpy(dtype=float)
    lon = unique["lon"].to_numpy(dtype=float)

    # Pairwise distance matrix [n_nodes, n_nodes]
    dist = haversine_matrix(np.column_stack([lat, lon]))
    np.fill_diagonal(dist, np.inf)

    edges: set[tuple[int, int]] = set()
    if n_nodes > 0:
        # Select the k nearest neighbours (excluding self via the inf diagonal)
        # without sorting the full distance matrix.
        kth = min(k, n_nodes - 1)
        nearest = np.argpartition(dist, kth=kth, axis=1)[:, :k]
        candidate_dist = np.take_along_axis(dist, nearest, axis=1)
        sorted_idx = np.argsort(candidate_dist, axis=1)
        nearest_sorted = np.take_along_axis(nearest, sorted_idx, axis=1)
        within = np.take_along_axis(dist, nearest_sorted, axis=1) <= max_dist_km

        rows = np.repeat(np.arange(n_nodes), nearest.shape[1])
        cols = nearest_sorted.ravel()
        mask = within.ravel()
        edges = set(zip(rows[mask].tolist(), cols[mask].tolist()))

    if undirected:
        edges = {(min(u, v), max(u, v)) for u, v in edges}

    edge_list = sorted(edges)

    if edge_list:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        if undirected:
            # Duplicate for the reverse direction to keep the graph undirected.
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            distances = np.array([dist[u, v] for u, v in edge_list])
            distances_full = np.concatenate([distances, distances])
        else:
            distances = np.array([dist[u, v] for u, v in edge_list])
            distances_full = distances

        sigma = float(sigma_km)
        if sigma == 0.0:
            sigma = 1.0
        weights = np.exp(-(distances_full ** 2) / (2.0 * sigma ** 2))
        edge_weight = torch.tensor(weights, dtype=torch.float)
        edge_attr = torch.tensor(distances_full, dtype=torch.float)

        if row_normalize:
            edge_weight = _row_normalize_edge_weight(edge_index, edge_weight, n_nodes)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)
        edge_attr = torch.empty((0,), dtype=torch.float)

    pos = torch.tensor(np.column_stack([lat, lon]), dtype=torch.float)

    return {
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_attr": edge_attr,
        "node_index": node_index,
        "pos": pos,
    }


def _row_normalize_edge_weight(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    """Return edge weights normalised so incoming weights sum to one per node."""
    deg = torch.zeros(n_nodes, dtype=edge_weight.dtype)
    deg.index_add_(0, edge_index[1], edge_weight)
    deg = deg.clamp(min=1e-12)
    return edge_weight / deg[edge_index[1]]


def build_wind_weighted_graph(
    points: pd.DataFrame,
    wind_u: np.ndarray,
    wind_v: np.ndarray,
    k: int,
    max_dist_km: float,
    sigma_km: float | None = None,
    wind_align_alpha: float | None = None,
    row_normalize: bool | None = None,
) -> dict:
    """Build a directed, daily wind-weighted graph.

    Edge weight from station ``i`` to ``j`` is:
        ``A_ij = exp(-d_ij^2 / (2 sigma^2)) * (1 + alpha * max(0, cos_align_ij))``
    where ``cos_align_ij`` is the cosine of the angle between the vector from
    ``i`` to ``j`` and the wind vector at the target ``j``.  The boost is only
    applied when wind blows from ``i`` toward ``j``.

    Parameters
    ----------
    points:
        DataFrame with columns ``station_name``, ``lat``, ``lon``.
    wind_u, wind_v:
        Per-station wind components (m/s) aligned with ``points`` rows.
    k, max_dist_km:
        k-NN and distance cutoff.
    sigma_km:
        Gaussian length scale.  Defaults to ``graph.sigma_km`` (35.0).
    wind_align_alpha:
        Wind-alignment boost coefficient.  Defaults to
        ``graph.wind_align_alpha`` (0.75).
    row_normalize:
        Whether to row-normalise incoming weights.  Defaults to
        ``graph.row_normalize`` (False).

    Returns
    -------
    dict compatible with :func:`build_graph` plus ``wind_align`` edge attribute.
    """
    cfg = load_constants().get("graph", {})
    if sigma_km is None:
        sigma_km = float(cfg.get("sigma_km", 35.0))
    if wind_align_alpha is None:
        wind_align_alpha = float(cfg.get("wind_align_alpha", 0.75))
    if row_normalize is None:
        row_normalize = bool(cfg.get("row_normalize", False))

    graph = build_graph(
        points, k, max_dist_km, sigma_km=sigma_km, undirected=False, row_normalize=False
    )
    edge_index = graph["edge_index"]
    if edge_index.shape[1] == 0:
        graph["wind_align"] = graph["edge_weight"].clone()
        return graph

    unique = points.drop_duplicates(subset="station_name").reset_index(drop=True)
    lat = unique["lat"].to_numpy(dtype=float)
    lon = unique["lon"].to_numpy(dtype=float)

    # Vector from source i to target j in (north, east) components.
    # Wind u/v are (east, north), so we order edge displacement as (north, east)
    # to match.
    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    dnorth = lat[dst] - lat[src]
    deast = lon[dst] - lon[src]
    edge_vec = np.column_stack([dnorth, deast])
    target_wind = np.column_stack([wind_v[dst], wind_u[dst]])

    cos_align = np.einsum("ij,ij->i", edge_vec, target_wind)
    norm_edge = np.linalg.norm(edge_vec, axis=1)
    norm_wind = np.linalg.norm(target_wind, axis=1)
    denom = norm_edge * norm_wind
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_align = np.where(denom > 0, cos_align / denom, 0.0)
    cos_align = np.clip(cos_align, -1.0, 1.0)

    boost = 1.0 + wind_align_alpha * np.maximum(0.0, cos_align)
    weights = graph["edge_weight"].numpy() * boost
    edge_weight = torch.tensor(weights, dtype=torch.float)
    wind_align = torch.tensor(cos_align, dtype=torch.float)

    if row_normalize:
        edge_weight = _row_normalize_edge_weight(
            edge_index, edge_weight, len(unique)
        )

    graph["edge_weight"] = edge_weight
    graph["wind_align"] = wind_align
    return graph

"""PyTorch Geometric dataset builder for daily PhysGNNAQ snapshots."""





def _pm25_derived_columns(cols: list[str]) -> list[str]:
    """Return columns that are derived from historical PM2.5 values."""
    return [c for c in cols if c.startswith("pm25_lag") or c.startswith("pm25_roll")]


class STGNNDataset:
    """Daily snapshot dataset for spatio-temporal graph neural networks.

    The dataset reads the aligned feature matrix, applies train-only
    imputation and encoding, and emits one ``torch_geometric.data.Data``
    object per date.

    Parameters
    ----------
    feature_path:
        Path to ``feature_matrix.parquet``.
    graph:
        Graph dict returned by ``build_graph`` containing ``node_index`` and
        ``edge_index``.
    train_mask_col:
        Column that identifies training rows (value ``'train'``).
    target_col:
        Name of the target column.
    drop_cols:
        Additional columns to drop beyond the default non-predictive set.
    """

    def __init__(
        self,
        feature_path: str | os.PathLike,
        graph: dict,
        train_mask_col: str = "split",
        target_col: str = "pm25",
        drop_cols: list[str] | None = None,
    ):
        self.feature_path = feature_path
        self.graph = graph
        self.train_mask_col = train_mask_col
        self.target_col = target_col
        self.drop_cols = list(drop_cols) if drop_cols is not None else []

        self.node_index = graph["node_index"]
        self.n_nodes = len(self.node_index)
        self.edge_index = graph["edge_index"]
        self.edge_weight = graph.get("edge_weight")
        self.edge_attr = graph.get("edge_attr")

        df = pd.read_parquet(feature_path)
        df[self.train_mask_col] = df[self.train_mask_col].astype(str)
        # Embargo rows must not participate in message passing or physics loss.
        df = df[df[self.train_mask_col] != "embargo"].copy()

        # Default non-predictive columns.
        exclude = {
            "station_name",
            "city",
            "date_ist",
            self.target_col,
            self.train_mask_col,
            "station_fold",
            "location_id",
            "sensor_id",
            "location_name",
        }
        exclude.update(self.drop_cols)
        exclude.update(_pm25_derived_columns(df.columns.tolist()))

        feature_cols = [c for c in df.columns if c not in exclude]

        # Split before any fitting to avoid leakage.
        train_df = df[df[self.train_mask_col] == "train"].copy()
        if train_df.empty:
            raise ValueError(f"No training rows found in {feature_path}")

        def _is_categorical(s: pd.Series) -> bool:
            return bool(
                pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)
            )

        # One-hot encode categorical columns fit on training rows only.
        categorical_cols = [c for c in feature_cols if _is_categorical(df[c])]

        self.encoder: OneHotEncoder | None = None
        self.encoded_feature_names: list[str] = []
        if categorical_cols:
            self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            cat_train = train_df[categorical_cols].astype(str)
            self.encoder.fit(cat_train)
            self.encoded_feature_names = list(self.encoder.get_feature_names_out(categorical_cols))

        numeric_cols = [c for c in feature_cols if c not in categorical_cols]

        # Train-only median imputation for numeric columns.
        self.imputer = SimpleImputer(strategy="median")
        if numeric_cols:
            self.imputer.fit(train_df[numeric_cols].astype(float))
        else:
            # Fit on empty array with the expected number of features (zero).
            self.imputer.fit(np.empty((0, 0)))

        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.feature_names = numeric_cols + self.encoded_feature_names
        self.n_features = len(self.feature_names)

        # Global train feature vector used for stations absent on a given day.
        if numeric_cols:
            train_numeric = self.imputer.transform(train_df[numeric_cols].astype(float))
        else:
            train_numeric = np.empty((len(train_df), 0))
        if self.encoder is not None:
            train_encoded = self.encoder.transform(train_df[categorical_cols].astype(str))
            train_features = np.concatenate([train_numeric, train_encoded], axis=1)
        else:
            train_features = train_numeric
        self.global_train_feature_vector = np.median(train_features, axis=0)

        # Store a lookup of rows by station and date for fast snapshot building.
        df = df.sort_values(["date_ist", "station_name"]).reset_index(drop=True)
        self.df = df
        self.dates = sorted(df["date_ist"].unique())

    def __len__(self) -> int:
        return len(self.dates)

    def __getitem__(self, idx: int) -> Data:
        date = self.dates[idx]
        day_df = self.df[self.df["date_ist"] == date].copy()

        # Start from the global train feature vector; absent stations keep it.
        x = np.tile(self.global_train_feature_vector, (self.n_nodes, 1)).astype(float)
        y = np.full(self.n_nodes, np.nan, dtype=float)
        train_mask = np.zeros(self.n_nodes, dtype=bool)
        val_mask = np.zeros(self.n_nodes, dtype=bool)
        test_mask = np.zeros(self.n_nodes, dtype=bool)
        missing_mask = np.ones(self.n_nodes, dtype=bool)

        if day_df.empty:
            return Data(
                x=torch.tensor(x, dtype=torch.float),
                y=torch.tensor(y, dtype=torch.float),
                train_mask=torch.tensor(train_mask, dtype=torch.bool),
                val_mask=torch.tensor(val_mask, dtype=torch.bool),
                test_mask=torch.tensor(test_mask, dtype=torch.bool),
                missing_mask=torch.tensor(missing_mask, dtype=torch.bool),
                edge_index=self.edge_index,
                edge_weight=self.edge_weight,
                edge_attr=self.edge_attr,
                date=str(date),
                num_nodes=self.n_nodes,
            )

        day_df = day_df[day_df["station_name"].isin(self.node_index)]

        # Vectorized feature transforms.
        if self.numeric_cols:
            numeric_arr = self.imputer.transform(day_df[self.numeric_cols].astype(float))
        else:
            numeric_arr = np.empty((len(day_df), 0))
        if self.encoder is not None:
            cat_arr = self.encoder.transform(day_df[self.categorical_cols].astype(str))
            features = np.concatenate([numeric_arr, cat_arr], axis=1)
        else:
            features = numeric_arr

        node_ids = day_df["station_name"].map(self.node_index).to_numpy(dtype=int)
        x[node_ids] = features
        y[node_ids] = day_df[self.target_col].to_numpy(dtype=float)
        missing_mask[node_ids] = False

        splits = day_df[self.train_mask_col].astype(str).to_numpy()
        train_mask[node_ids[splits == "train"]] = True
        test_mask[node_ids[splits == "test"]] = True
        val_mask[node_ids[splits == "val"]] = True

        data = Data(
            x=torch.tensor(x, dtype=torch.float),
            y=torch.tensor(y, dtype=torch.float),
            train_mask=torch.tensor(train_mask, dtype=torch.bool),
            val_mask=torch.tensor(val_mask, dtype=torch.bool),
            test_mask=torch.tensor(test_mask, dtype=torch.bool),
            missing_mask=torch.tensor(missing_mask, dtype=torch.bool),
            edge_index=self.edge_index,
            edge_weight=self.edge_weight,
            edge_attr=self.edge_attr,
            date=str(date),
            num_nodes=self.n_nodes,
        )
        return data


class TemporalSTGNNDataset(STGNNDataset):
    """Dataset that produces ``[N, T, F]`` temporal windows for a GRU encoder.

    Each ``__getitem__`` returns a ``Data`` object whose ``x`` tensor has
    shape ``[N_nodes, T, F]`` — the current day stacked with the preceding
    ``T − 1`` days.  Days at the start of the series are zero-padded on the
    left.  Masks (train/val/test) are taken from the current (rightmost) day
    only.

    Parameters
    ----------
    temporal_window:
        Number of days T in the lookback window (default 7).
    **kwargs:
        All other arguments forwarded to :class:`STGNNDataset`.
    """

    def __init__(self, *args, temporal_window: int = 7, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_window = temporal_window

        # Pre-build all single-day feature arrays for efficient windowing.
        self._day_features: list[np.ndarray] = []
        for idx in range(len(self.dates)):
            data = super().__getitem__(idx)
            self._day_features.append(data.x.numpy())  # [N, F]

    def __getitem__(self, idx: int) -> Data:
        # Build the current-day snapshot (for masks/targets/edges).
        current = super().__getitem__(idx)

        # Stack T days: [T, N, F] then transpose to [N, T, F].
        window = []
        for t in range(self.temporal_window):
            src_idx = idx - (self.temporal_window - 1 - t)
            if src_idx < 0:
                # Zero-pad for days before the start of the series.
                window.append(np.zeros_like(self._day_features[0]))
            else:
                window.append(self._day_features[src_idx])

        x_temporal = np.stack(window, axis=1)  # [N, T, F]
        current.x = torch.tensor(x_temporal, dtype=torch.float)
        return current



def _point_value(pred: torch.Tensor) -> torch.Tensor:
    """Extract the point prediction used by physics terms.

    Quantile outputs use q50 (column 1); Gaussian/other use column 0;
    1-D inputs are returned unchanged.
    """
    if pred.dim() > 1:
        if pred.shape[1] == 3:
            return pred[:, 1]
        return pred[:, 0]
    return pred


def _aod_consistency_loss(
    pred_value: torch.Tensor,
    aod: torch.Tensor,
    rh: torch.Tensor,
    blh: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Soft AOD-monotonicity / gradient-consistency loss on unlabeled nodes.

    The relationship ``PM2.5 ~ AOD * (1/(1-RH/100))^0.6 / (BLH+100)`` is not a
    universal physical law, but it encodes the expected qualitative behaviour:
    higher aerosol optical depth, higher humidity (hygroscopic growth) and a
    lower boundary-layer lid should be associated with higher surface PM2.5.
    The loss compares the z-score of the model's point prediction with the
    z-score of this physics-informed proxy.  Because the proxy is only a soft
    constraint, the loss is applied to unlabeled nodes so it cannot circularly
    reinforce the same information already present in the engineered feature.

    RH is clipped at 99 % to avoid division by zero; BLH is clipped at 1 m.
    Rows with NaN AOD/RH/BLH are excluded from the loss.
    """
    valid = (
        mask
        & torch.isfinite(aod)
        & torch.isfinite(rh)
        & torch.isfinite(blh)
    )
    if valid.sum() == 0:
        return torch.tensor(0.0, device=pred_value.device)

    pred_m = pred_value[valid]
    aod_m = aod[valid]
    rh_m = rh[valid]
    blh_m = blh[valid]

    # Soft physics proxy.  RH in %, BLH in m.
    rh_frac = torch.clamp(rh_m / 100.0, max=0.99)
    proxy = aod_m * (1.0 / (1.0 - rh_frac)) ** 0.6 / (torch.clamp(blh_m, min=1.0) + 100.0)

    def _zscore(t: torch.Tensor) -> torch.Tensor:
        return (t - t.mean()) / (t.std(unbiased=False) + eps)

    return torch.nn.functional.mse_loss(_zscore(pred_m), _zscore(proxy))


def _wind_direction_loss(
    pred_value: torch.Tensor,
    edge_index: torch.Tensor,
    wind_align: torch.Tensor | None,
) -> torch.Tensor:
    """Wind-direction soft constraint.

    Sign convention: ``wind_align`` for edge ``i -> j`` is the cosine of the
    angle between the vector from ``i`` to ``j`` and the wind vector at the
    target ``j``.  It is positive when wind at ``j`` blows from ``i`` toward
    ``j`` (i.e. pollution from ``i`` is advected toward ``j``).  The loss
    penalises cases where ``pred[j] < pred[i]`` while ``wind_align > 0``.

    This is a soft monotonicity constraint on downwind concentration
    gradients, not a full advection-diffusion PDE.
    """
    n_edges = edge_index.shape[1]
    if n_edges == 0:
        return torch.tensor(0.0, device=pred_value.device)

    src, dst = edge_index[0], edge_index[1]
    diff = pred_value[dst] - pred_value[src]
    if wind_align is None:
        return torch.tensor(0.0, device=pred_value.device)

    penalty = torch.relu(-diff * wind_align)
    return penalty.mean()


def physics_loss(
    pred: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None = None,
    alpha_spatial: float = 1.0,
    alpha_temporal: float = 1.0,
    alpha_aod: float = 0.0,
    alpha_wind: float = 0.0,
    prev_pred: torch.Tensor | None = None,
    aod: torch.Tensor | None = None,
    rh: torch.Tensor | None = None,
    blh: torch.Tensor | None = None,
    train_mask: torch.Tensor | None = None,
    unlabeled_mask: torch.Tensor | None = None,
    wind_align: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute physics-informed regularisation losses.

    The loss has four terms:

    * Spatial smoothness: ``MSE(pred[src] - pred[dst])`` over graph edges,
      weighted by ``edge_weight`` when provided.
    * Temporal smoothness: ``MSE(pred[t] - pred[t-1])`` across consecutive
      daily snapshots.
    * AOD consistency: z-score MSE between predictions and the RH/BLH-adjusted
      AOD proxy, applied only to unlabeled (non-train) nodes.
    * Wind direction: penalises concentration gradients that contradict wind
      transport along directed edges.

    Parameters
    ----------
    pred:
        Predictions of shape ``[n_nodes, ...]``.  For quantile outputs the
        median channel (``pred[:, 1]``) is treated as the point prediction.
    edge_index:
        Edge index of shape ``[2, n_edges]``.
    edge_weight:
        Optional edge weights of shape ``[n_edges]``.  Defaults to uniform
        weights.
    alpha_spatial, alpha_temporal, alpha_aod, alpha_wind:
        Weights for the four loss terms.
    prev_pred:
        Optional predictions from the previous daily snapshot.
    aod, rh, blh:
        AOD, relative humidity (%), and boundary-layer height values of shape
        ``[n_nodes]``.  Required when ``alpha_aod > 0``.
    train_mask:
        Boolean mask of labeled training nodes.  The AOD-consistency loss is
        computed on ``~train_mask`` by default, unless ``unlabeled_mask`` is
        provided.
    unlabeled_mask:
        Explicit boolean mask for nodes where AOD-consistency applies.
    wind_align:
        Edge attribute of shape ``[n_edges]`` giving cosine wind alignment for
        each directed edge.  Required when ``alpha_wind > 0``.

    Returns
    -------
    loss:
        Scalar regularisation loss.
    components:
        Dictionary with ``spatial``, ``temporal``, ``aod``, ``wind`` and
        ``total`` values.
    """
    pred_value = _point_value(pred)

    n_edges = edge_index.shape[1]
    device = pred.device

    spatial = torch.tensor(0.0, device=device)
    if n_edges > 0:
        src, dst = edge_index[0], edge_index[1]
        diff = pred_value[src] - pred_value[dst]
        sq_diff = diff ** 2
        if edge_weight is not None:
            sq_diff = sq_diff * edge_weight
        spatial = sq_diff.mean()

    temporal = torch.tensor(0.0, device=device)
    if prev_pred is not None:
        prev_value = _point_value(prev_pred)
        temporal = ((pred_value - prev_value) ** 2).mean()

    aod_loss = torch.tensor(0.0, device=device)
    if alpha_aod > 0.0:
        if aod is None or rh is None or blh is None:
            raise ValueError("aod, rh and blh are required when alpha_aod > 0")
        if unlabeled_mask is None:
            if train_mask is None:
                raise ValueError(
                    "train_mask or unlabeled_mask is required when alpha_aod > 0"
                )
            unlabeled_mask = ~train_mask
        aod_loss = _aod_consistency_loss(pred_value, aod, rh, blh, unlabeled_mask)

    wind_loss = torch.tensor(0.0, device=device)
    if alpha_wind > 0.0:
        wind_loss = _wind_direction_loss(pred_value, edge_index, wind_align)

    total = (
        alpha_spatial * spatial
        + alpha_temporal * temporal
        + alpha_aod * aod_loss
        + alpha_wind * wind_loss
    )
    components = {
        "spatial": float(spatial.item()),
        "temporal": float(temporal.item()),
        "aod": float(aod_loss.item()),
        "wind": float(wind_loss.item()),
        "total": float(total.item()),
    }
    return total, components

"""Pinball (quantile) loss for uncertainty-aware PM2.5 prediction."""




def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: list[float] | tuple[float, ...] = (0.05, 0.50, 0.95),
) -> torch.Tensor:
    """Compute the pinball loss across multiple quantiles.

    For quantile *q*, under-prediction is penalised by *q* and
    over-prediction by *(1 − q)*.  At q = 0.95, missing high is punished
    19× harder than missing low, so the model learns the 95th percentile.

    Parameters
    ----------
    pred:
        Model output of shape ``[N, Q]`` where ``Q = len(quantiles)``.
        Columns are ordered from lowest to highest quantile.
    target:
        Ground-truth values of shape ``[N]``.
    quantiles:
        The quantile levels corresponding to each column of ``pred``.

    Returns
    -------
    Scalar mean pinball loss.
    """
    if pred.dim() == 1:
        pred = pred.unsqueeze(-1)
    assert pred.shape[1] == len(quantiles), (
        f"pred has {pred.shape[1]} columns but {len(quantiles)} quantiles given"
    )

    target = target.unsqueeze(-1)  # [N, 1]
    errors = target - pred          # [N, Q]

    losses = []
    for i, q in enumerate(quantiles):
        e = errors[:, i]
        losses.append(torch.mean(torch.max(q * e, (q - 1.0) * e)))
    return sum(losses) / len(losses)


def coverage_and_width(
    pred: torch.Tensor,
    target: torch.Tensor,
    lower_idx: int = 0,
    upper_idx: int = 2,
) -> tuple[float, float]:
    """Compute PICP (coverage) and MPIW (mean width) from quantile predictions.

    Parameters
    ----------
    pred:
        ``[N, Q]`` quantile predictions.
    target:
        ``[N]`` ground truth.
    lower_idx, upper_idx:
        Column indices for the lower and upper bounds of the prediction
        interval (default: q05 and q95).

    Returns
    -------
    (picp, mpiw) tuple.
    """
    lower = pred[:, lower_idx]
    upper = pred[:, upper_idx]
    covered = ((target >= lower) & (target <= upper)).float()
    picp = float(covered.mean().item())
    mpiw = float((upper - lower).mean().item())
    return picp, mpiw


"""Training and evaluation helpers for PhysGNNAQ."""







def _get_z_score_90() -> float:
    """Return the configured 90 % z-score."""
    cfg = load_constants(
        Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    )
    return float(cfg["st_gnn"]["z_score_90"])


def gaussian_nll(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood for ``[mean, log_variance]`` outputs."""
    mean, log_var = pred[:, 0], pred[:, 1]
    inv_var = torch.exp(-log_var)
    return torch.mean(0.5 * (inv_var * (target - mean) ** 2 + log_var))


def _observed_mask(y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Return a boolean mask for observed (non-NaN) targets, optionally
    restricted by ``mask``.
    """
    valid = ~torch.isnan(y)
    if mask is not None:
        valid = valid & mask
    return valid


def _point_prediction(pred: torch.Tensor, uncertainty: str) -> torch.Tensor:
    """Extract the point prediction from model outputs."""
    if uncertainty == "gaussian":
        return pred[:, 0]
    if uncertainty == "quantile":
        return pred[:, 1]  # q50 = median
    return pred.view(-1)


def _compute_metrics(
    pred: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    uncertainty: str,
) -> dict[str, float]:
    """Compute regression metrics on masked, observed targets."""
    valid = _observed_mask(y, mask)
    metrics: dict[str, float] = {
        "n": int(valid.sum().item()),
        "loss": float("nan"),
        "nll": float("nan"),
        "rmse": float("nan"),
        "mae": float("nan"),
        "r2": float("nan"),
        "coverage_90": float("nan"),
    }
    if valid.sum() == 0:
        return metrics

    pred_valid = pred[valid]
    y_valid = y[valid]
    point = _point_prediction(pred_valid, uncertainty)

    if uncertainty == "gaussian":
        metrics["loss"] = float(gaussian_nll(pred_valid, y_valid).item())
        metrics["nll"] = metrics["loss"]
        mean, log_var = pred_valid[:, 0], pred_valid[:, 1]
        std = torch.exp(0.5 * log_var)
        z = _get_z_score_90()
        lower = mean - z * std
        upper = mean + z * std
        metrics["coverage_90"] = float(((y_valid >= lower) & (y_valid <= upper)).float().mean().item())
    elif uncertainty == "quantile":
        metrics["loss"] = float(pinball_loss(pred_valid, y_valid).item())
        metrics["nll"] = float("nan")
        picp, mpiw = coverage_and_width(pred_valid, y_valid)
        metrics["coverage_90"] = picp
        metrics["mpiw"] = mpiw
    else:
        metrics["loss"] = float(torch.nn.functional.mse_loss(point, y_valid).item())
        metrics["nll"] = float("nan")

    metrics["rmse"] = float(torch.sqrt(torch.nn.functional.mse_loss(point, y_valid)).item())
    metrics["mae"] = float(torch.nn.functional.l1_loss(point, y_valid).item())

    y_np = y_valid.detach().cpu().numpy()
    p_np = point.detach().cpu().numpy()
    if len(np.unique(y_np)) > 1:
        metrics["r2"] = float(r2_score(y_np, p_np))
    else:
        metrics["r2"] = float("nan")
    return metrics


def train_epoch(
    model: torch.nn.Module,
    loader: list | torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    uncertainty: str = "gaussian",
    physics_alpha: float | None = None,
    alpha_spatial: float | None = None,
    alpha_temporal: float | None = None,
    alpha_aod: float | None = None,
    alpha_wind: float | None = None,
    prev_pred_callback: object | None = None,
    max_grad_norm: float | None = None,
) -> dict[str, float]:
    """Run one training epoch.

    Loss is computed only on nodes where ``data.train_mask`` is ``True`` and
    the target is observed.  Physics regularisation is applied across all nodes
    when the corresponding alpha is positive.  AOD-consistency is restricted to
    non-train nodes to avoid circularity.
    """
    cfg = load_constants(
        Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    )
    if physics_alpha is None:
        physics_alpha = float(cfg["st_gnn"]["physics_alpha"])
    if alpha_spatial is None:
        alpha_spatial = float(cfg["losses"]["physics"]["alpha_spatial"])
    if alpha_temporal is None:
        alpha_temporal = float(cfg["losses"]["physics"]["alpha_temporal"])
    if alpha_aod is None:
        alpha_aod = float(cfg["losses"]["physics"].get("alpha_aod", 0.0))
    if alpha_wind is None:
        alpha_wind = float(cfg["losses"]["physics"].get("alpha_wind", 0.0))

    model.train()
    total_loss = 0.0
    total_supervised = 0.0
    total_physics = 0.0
    n_batches = 0

    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_weight)

        valid = _observed_mask(data.y, data.train_mask)
        if valid.sum() == 0:
            continue

        if uncertainty == "gaussian":
            supervised = gaussian_nll(out[valid], data.y[valid])
        elif uncertainty == "quantile":
            supervised = pinball_loss(out[valid], data.y[valid])
        else:
            supervised = torch.nn.functional.mse_loss(out[valid].view(-1), data.y[valid])

        physics = torch.tensor(0.0, device=device)
        if physics_alpha > 0.0 or alpha_aod > 0.0 or alpha_wind > 0.0:
            prev = prev_pred_callback(data) if prev_pred_callback is not None else None
            physics_kwargs: dict[str, Any] = {
                "alpha_spatial": alpha_spatial,
                "alpha_temporal": alpha_temporal,
                "alpha_aod": alpha_aod,
                "alpha_wind": alpha_wind,
                "prev_pred": prev,
                "train_mask": getattr(data, "train_mask", None),
            }
            if alpha_aod > 0.0:
                for col in ("aod", "rh", "blh"):
                    if hasattr(data, col):
                        physics_kwargs[col] = getattr(data, col)
            if alpha_wind > 0.0 and hasattr(data, "wind_align"):
                physics_kwargs["wind_align"] = data.wind_align

            physics, _ = physics_loss(out, data.edge_index, data.edge_weight, **physics_kwargs)

        loss = supervised + physics_alpha * physics
        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += float(loss.item())
        total_supervised += float(supervised.item())
        total_physics += float(physics.item())
        n_batches += 1

    if n_batches == 0:
        return {"loss": float("nan"), "supervised": float("nan"), "physics": float("nan")}
    return {
        "loss": total_loss / n_batches,
        "supervised": total_supervised / n_batches,
        "physics": total_physics / n_batches,
    }


def eval_epoch(
    model: torch.nn.Module,
    loader: list | torch.utils.data.DataLoader,
    device: torch.device,
    uncertainty: str = "gaussian",
) -> dict[str, dict[str, float]]:
    """Run evaluation over train/val/test masks.

    Returns per-mask metrics keyed by ``train``, ``val`` and ``test``.
    Masks that are absent or empty are still present with NaN values.
    """
    model.eval()
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_masks: dict[str, list[torch.Tensor]] = {"train": [], "val": [], "test": []}

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.edge_weight)
            all_preds.append(out)
            all_targets.append(data.y)
            for key in all_masks:
                mask = getattr(data, f"{key}_mask", None)
                if mask is None:
                    mask = torch.zeros_like(data.y, dtype=torch.bool)
                all_masks[key].append(mask)

    pred = torch.cat(all_preds, dim=0)
    y = torch.cat(all_targets, dim=0)
    results: dict[str, dict[str, float]] = {}
    for key in all_masks:
        mask = torch.cat(all_masks[key], dim=0)
        results[key] = _compute_metrics(pred, y, mask, uncertainty)
    return results


def _log_experiment(
    params: dict[str, Any],
    metrics: dict[str, float],
    final_metrics: dict[str, Any] | None = None,
    artifacts: list[str] | None = None,
) -> None:
    """Log training run to MLflow if available, else JSON fallback.

    This is fire-and-forget: failures are silently ignored so training
    never breaks due to logging issues.
    """
    import json
    import datetime

    # Flatten final_metrics into metrics dict.
    flat_metrics = dict(metrics)
    if final_metrics:
        for split_name, split_vals in final_metrics.items():
            if isinstance(split_vals, dict):
                for k, v in split_vals.items():
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        flat_metrics[f"{split_name}_{k}"] = v

    try:
        import mlflow  # type: ignore[import-not-found]

        with mlflow.start_run(nested=True):
            safe_params = {k: str(v) for k, v in params.items()}
            mlflow.log_params(safe_params)
            mlflow.log_metrics(flat_metrics)
            if artifacts:
                for path in artifacts:
                    mlflow.log_artifact(path)
    except ImportError:
        # Fallback: write to reports/logs/<timestamp>.json
        try:
            log_dir = Path(__file__).resolve().parent.parent / "reports" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            seed = params.get("seed", "noseed")
            log_path = log_dir / f"run_{ts}_seed{seed}.json"
            record = {"params": params, "metrics": flat_metrics}
            with log_path.open("w") as f:
                json.dump(record, f, indent=2, default=str)
        except Exception:
            pass
    except Exception:
        pass


def train_model(
    model: torch.nn.Module,
    train_loader: list,
    val_loader: list,
    device: torch.device,
    epochs: int | None = None,
    patience: int | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    max_grad_norm: float | None = None,
    uncertainty: str | None = None,
    physics_alpha: float | None = None,
    alpha_spatial: float | None = None,
    alpha_temporal: float | None = None,
    alpha_aod: float | None = None,
    alpha_wind: float | None = None,
    scheduler_type: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Full training loop with early stopping, cosine LR, gradient clipping.

    Returns
    -------
    dict with ``best_state_dict``, ``best_epoch``, ``best_val_loss``,
    ``history`` (list of per-epoch train/val dicts), and ``final_metrics``.
    """
    cfg = load_constants(
        Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    )
    st = cfg["st_gnn"]
    if epochs is None:
        epochs = int(st["epochs"])
    if patience is None:
        patience = int(st["patience"])
    if lr is None:
        lr = float(st["lr"])
    if weight_decay is None:
        weight_decay = float(st["weight_decay"])
    if max_grad_norm is None:
        max_grad_norm = float(st.get("max_grad_norm", 1.0))
    if uncertainty is None:
        uncertainty = str(st["uncertainty"])
    if scheduler_type is None:
        scheduler_type = str(st.get("scheduler", "cosine"))
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = None
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch(
            model, train_loader, optimizer, device,
            uncertainty=uncertainty,
            physics_alpha=physics_alpha,
            alpha_spatial=alpha_spatial,
            alpha_temporal=alpha_temporal,
            alpha_aod=alpha_aod,
            alpha_wind=alpha_wind,
            max_grad_norm=max_grad_norm,
        )
        val_metrics = eval_epoch(model, val_loader, device, uncertainty=uncertainty)
        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        val_loss = val_metrics.get("val", val_metrics.get("test", {}))
        val_loss_scalar = val_loss.get("loss", val_loss.get("rmse", float("inf")))
        if np.isnan(val_loss_scalar):
            val_loss_scalar = float("inf")

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        if val_loss_scalar < best_val_loss:
            best_val_loss = val_loss_scalar
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics = eval_epoch(model, val_loader, device, uncertainty=uncertainty)

    # Optional MLflow logging.
    _log_experiment(
        params={
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "lr": lr,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "uncertainty": uncertainty,
            "scheduler": scheduler_type,
            "physics_alpha": physics_alpha,
            "seed": seed,
        },
        metrics={"best_val_loss": best_val_loss},
        final_metrics=final_metrics,
    )

    return {
        "best_state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "final_metrics": final_metrics,
    }


def run_multi_seed(
    model_factory: callable,
    train_loader: list,
    val_loader: list,
    device: torch.device,
    seeds: list[int] | None = None,
    **train_kwargs: Any,
) -> dict[str, Any]:
    """Run ``train_model`` over multiple seeds and aggregate metrics.

    Parameters
    ----------
    model_factory:
        Callable returning a fresh model instance.
    seeds:
        List of random seeds.  Defaults to ``[42, 43, 44]`` (3 seeds).

    Returns
    -------
    dict with ``per_seed`` results and ``summary`` (mean ± std of key metrics).
    """
    cfg = load_constants(
        Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    )
    if seeds is None:
        base = int(cfg["seed_global"])
        n = int(cfg.get("seeds_headline", 3))
        seeds = list(range(base, base + n))

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        model = model_factory()
        result = train_model(
            model, train_loader, val_loader, device, seed=seed, **train_kwargs
        )
        result["seed"] = seed
        per_seed.append(result)

    # Aggregate key metrics across seeds.
    metric_keys = ["rmse", "mae", "r2", "coverage_90"]
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = []
        for r in per_seed:
            fm = r["final_metrics"]
            v = fm.get("val", fm.get("test", {})).get(key, float("nan"))
            if not np.isnan(v):
                vals.append(v)
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {"per_seed": per_seed, "summary": summary}
