from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from src.utils import haversine_distance
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from torch_geometric.data import Data

"""Static spatial graph construction over monitoring stations."""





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
    from src.constants import load_constants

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
    dist = haversine_distance(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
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


def _cosine_similarity_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity of wind vectors (u, v)."""
    norm_u = np.linalg.norm(u, axis=1, keepdims=True)
    norm_v = np.linalg.norm(v, axis=1, keepdims=True)
    denom = norm_u * norm_v.T
    denom = np.where(denom == 0, 1.0, denom)
    return (u @ v.T) / denom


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
    from src.constants import load_constants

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

