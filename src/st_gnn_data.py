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
) -> dict:
    """Build a static, undirected k-NN spatial graph over stations.

    Edge weights use a Gaussian kernel ``exp(-dist / sigma)`` where ``sigma``
    is the median haversine distance among the retained edges.  The graph has
    no self-loops and every edge is stored in both directions.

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

    Returns
    -------
    dict with keys:
        - ``edge_index``: ``torch.LongTensor`` of shape ``[2, n_edges]``.
        - ``edge_weight``: ``torch.FloatTensor`` of shape ``[n_edges]`` using
          ``exp(-dist / sigma)`` where ``sigma`` is the median edge distance;
          empty if there are no edges.
        - ``edge_attr``: ``torch.FloatTensor`` of edge distances in km.
        - ``node_index``: mapping from ``station_name`` to integer node id.
        - ``pos``: ``torch.FloatTensor`` of lat/lon for each node.
    """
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

    # Make undirected.
    undirected = {(min(u, v), max(u, v)) for u, v in edges}
    edge_list = sorted(undirected)

    if edge_list:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        # Duplicate for the reverse direction to keep the graph undirected.
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        distances = np.array([dist[u, v] for u, v in edge_list])
        distances_full = np.concatenate([distances, distances])
        sigma = float(np.median(distances))
        if sigma == 0.0:
            sigma = 1.0
        weights = np.exp(-distances_full / sigma)
        edge_weight = torch.tensor(weights, dtype=torch.float)
        edge_attr = torch.tensor(distances_full, dtype=torch.float)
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

