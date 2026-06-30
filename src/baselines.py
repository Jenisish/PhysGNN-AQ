from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

"""XGBoost quantile baseline wrapper for PhysGNN-AQ."""


class XGBoostQuantileRegressor(BaseEstimator, RegressorMixin):
    """XGBoost regressor that can target either mean or quantile loss."""

    def __init__(
        self,
        quantile: float | None = None,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        n_jobs: int = 4,
        random_state: int = 42,
    ):
        self.quantile = quantile
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "XGBoostQuantileRegressor":
        import xgboost
        from xgboost import XGBRegressor

        objective = "reg:squarederror" if self.quantile is None else "reg:quantileerror"
        params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }
        if self.quantile is not None:
            # XGBoost >= 2.0 uses quantile_alpha; older versions use alpha.
            if hasattr(xgboost, "__version__") and xgboost.__version__.split(".")[0] >= "2":
                params["quantile_alpha"] = self.quantile
            else:
                params["alpha"] = self.quantile
        self.model_ = XGBRegressor(objective=objective, **params)
        self.model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def build_quantile_pipeline(
    quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
    **kwargs: Any,
) -> list[Pipeline]:
    """Return a list of scikit-learn pipelines, one per XGBoost quantile.

    Useful for producing (q05, q50, q95) predictions from a tabular baseline
    without leaking target information.
    """
    pipelines = []
    for q in quantiles:
        reg = XGBoostQuantileRegressor(quantile=q, **kwargs)
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", reg)])
        pipelines.append(pipe)
    return pipelines


# ── IDW baseline ────────────────────────────────────────────────────────────────


class IDWRegressor(BaseEstimator, RegressorMixin):
    """Inverse Distance Weighting spatial interpolation baseline.

    Uses haversine distance between station coordinates. No feature matrix
    needed — pure spatial interpolation of PM2.5 from k-nearest train stations.
    """

    def __init__(self, k: int = 5, power: float = 2.0):
        self.k = k
        self.power = power

    def fit(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray, coords_train: np.ndarray | None = None
    ) -> "IDWRegressor":

        self.y_train_ = np.asarray(y).copy()
        if coords_train is not None:
            self.coords_train_ = np.asarray(coords_train)
        elif isinstance(X, pd.DataFrame) and {"lat", "lon"}.issubset(X.columns):
            self.coords_train_ = X[["lat", "lon"]].values
        else:
            raise ValueError("coords_train must be provided or X must have lat/lon columns")
        return self

    def predict(self, X: np.ndarray | pd.DataFrame, coords_test: np.ndarray | None = None) -> np.ndarray:
        from src.utils import haversine_distance

        if coords_test is not None:
            coords = np.asarray(coords_test)
        elif isinstance(X, pd.DataFrame) and {"lat", "lon"}.issubset(X.columns):
            coords = X[["lat", "lon"]].values
        else:
            raise ValueError("coords_test must be provided or X must have lat/lon columns")

        predictions = np.empty(len(coords))
        for i in range(len(coords)):
            dists = np.array([
                haversine_distance(coords[i, 0], coords[i, 1], ct[0], ct[1])
                for ct in self.coords_train_
            ])
            dists = np.maximum(dists, 1e-6)  # avoid division by zero
            k = min(self.k, len(dists))
            idx = np.argsort(dists)[:k]
            weights = 1.0 / (dists[idx] ** self.power)
            predictions[i] = np.sum(weights * self.y_train_[idx]) / np.sum(weights)
        return predictions


# ── Ordinary Kriging baseline ───────────────────────────────────────────────────


class OrdinaryKrigingRegressor(BaseEstimator, RegressorMixin):
    """Ordinary Kriging via exponential variogram fit.

    Uses scipy for distance computation. Produces point predictions only.
    """

    def __init__(self, range_km: float = 50.0, sill: float = 1.0, nugget: float = 0.1):
        self.range_km = range_km
        self.sill = sill
        self.nugget = nugget

    def _variogram(self, h: np.ndarray) -> np.ndarray:
        """Exponential variogram model."""
        return self.nugget + self.sill * (1.0 - np.exp(-3.0 * h / self.range_km))

    def fit(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray, coords_train: np.ndarray | None = None
    ) -> "OrdinaryKrigingRegressor":
        from src.utils import haversine_matrix

        self.y_train_ = np.asarray(y).copy()
        if coords_train is not None:
            self.coords_train_ = np.asarray(coords_train)
        elif isinstance(X, pd.DataFrame) and {"lat", "lon"}.issubset(X.columns):
            self.coords_train_ = X[["lat", "lon"]].values
        else:
            raise ValueError("coords_train must be provided or X must have lat/lon columns")

        dist_matrix = haversine_matrix(self.coords_train_)
        n = len(self.y_train_)
        gamma = self._variogram(dist_matrix)

        # Build Kriging system: augmented matrix with Lagrange multiplier.
        K = np.zeros((n + 1, n + 1))
        K[:n, :n] = gamma
        K[n, :n] = 1.0
        K[:n, n] = 1.0
        self.K_inv_ = np.linalg.pinv(K)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame, coords_test: np.ndarray | None = None) -> np.ndarray:
        from src.utils import haversine_distance

        if coords_test is not None:
            coords = np.asarray(coords_test)
        elif isinstance(X, pd.DataFrame) and {"lat", "lon"}.issubset(X.columns):
            coords = X[["lat", "lon"]].values
        else:
            raise ValueError("coords_test must be provided or X must have lat/lon columns")

        n = len(self.y_train_)
        predictions = np.empty(len(coords))

        for i in range(len(coords)):
            dists = np.array([
                haversine_distance(coords[i, 0], coords[i, 1], ct[0], ct[1])
                for ct in self.coords_train_
            ])
            k_vec = np.append(self._variogram(dists), 1.0)
            weights = self.K_inv_ @ k_vec
            predictions[i] = np.dot(weights[:n], self.y_train_)

        return predictions


# ── Random Forest quantile baseline ─────────────────────────────────────────────


class RFQuantileRegressor(BaseEstimator, RegressorMixin):
    """Quantile regression forest wrapper.

    Fits a standard RandomForest and extracts quantiles from the leaf
    distributions at prediction time.
    """

    def __init__(
        self,
        quantile: float = 0.50,
        n_estimators: int = 200,
        max_depth: int | None = None,
        random_state: int = 42,
        n_jobs: int = 4,
    ):
        self.quantile = quantile
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> "RFQuantileRegressor":
        from sklearn.ensemble import RandomForestRegressor

        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.rf_.fit(X, y)
        self.y_train_ = np.asarray(y).copy()
        # Store leaf indices for each training sample.
        self.train_leaves_ = self.rf_.apply(X)  # [n_samples, n_estimators]
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        test_leaves = self.rf_.apply(X)  # [n_test, n_estimators]
        predictions = np.empty(len(X))
        for i in range(len(X)):
            # Collect y values from training samples that share a leaf.
            leaf_values: list[float] = []
            for t in range(self.rf_.n_estimators):
                matches = self.train_leaves_[:, t] == test_leaves[i, t]
                leaf_values.extend(self.y_train_[matches].tolist())
            if leaf_values:
                predictions[i] = float(np.quantile(leaf_values, self.quantile))
            else:
                predictions[i] = float(np.median(self.y_train_))
        return predictions


# ── LightGBM quantile baseline (optional dependency) ───────────────────────────


class LightGBMQuantileRegressor(BaseEstimator, RegressorMixin):
    """LightGBM quantile regressor. Requires ``lightgbm`` to be installed."""

    def __init__(
        self,
        quantile: float = 0.50,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        random_state: int = 42,
        n_jobs: int = 4,
    ):
        self.quantile = quantile
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _import_lgb(self) -> Any:
        try:
            import lightgbm  # type: ignore[import-not-found]
            return lightgbm
        except ImportError:
            raise ImportError(
                "lightgbm is required for LightGBMQuantileRegressor. "
                "Install it with: pip install lightgbm"
            )

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> "LightGBMQuantileRegressor":
        lgb = self._import_lgb()
        self.model_ = lgb.LGBMRegressor(
            objective="quantile",
            alpha=self.quantile,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


# ── CatBoost quantile baseline (optional dependency) ───────────────────────────


class CatBoostQuantileRegressor(BaseEstimator, RegressorMixin):
    """CatBoost quantile regressor. Requires ``catboost`` to be installed."""

    def __init__(
        self,
        quantile: float = 0.50,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
        random_state: int = 42,
    ):
        self.quantile = quantile
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def _import_cb(self) -> Any:
        try:
            import catboost  # type: ignore[import-not-found]
            return catboost
        except ImportError:
            raise ImportError(
                "catboost is required for CatBoostQuantileRegressor. "
                "Install it with: pip install catboost"
            )

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> "CatBoostQuantileRegressor":
        cb = self._import_cb()
        self.model_ = cb.CatBoostRegressor(
            loss_function=f"Quantile:alpha={self.quantile}",
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            random_seed=self.random_state,
            verbose=0,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


# ── CNN-LSTM baseline (PyTorch) ─────────────────────────────────────────────────


class CNNLSTM(nn.Module):
    """1D-CNN + LSTM temporal baseline (no graph structure).

    Processes each station independently over a T-step temporal window.
    This is the "wrong approach" baseline — it ignores spatial dependencies.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        cnn_channels: int = 32,
        lstm_hidden: int = 64,
        kernel_size: int = 3,
        n_quantiles: int = 3,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, cnn_channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(cnn_channels, lstm_hidden, batch_first=True)
        self.head = nn.Linear(lstm_hidden, n_quantiles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Tensor of shape ``[N, T, F]`` (nodes × timesteps × features).

        Returns
        -------
        Tensor of shape ``[N, n_quantiles]``.
        """
        # Conv1d expects [N, C, T] — transpose from [N, T, F] to [N, F, T].
        h = self.conv(x.transpose(1, 2))      # [N, cnn_channels, T]
        h = h.transpose(1, 2)                 # [N, T, cnn_channels]
        _, (hn, _) = self.lstm(h)             # hn: [1, N, lstm_hidden]
        return self.head(hn.squeeze(0))       # [N, n_quantiles]


# ── Vanilla ST-GNN baseline ────────────────────────────────────────────────────


def build_vanilla_stgnn(
    in_channels: int,
    hidden_channels: int = 64,
    gru_hidden: int = 64,
    num_layers: int = 3,
    dropout: float = 0.1,
) -> Any:
    """Build a PhysGNNAQ with no physics and MSE-only loss (vanilla GNN baseline).

    This is not a new architecture — it reuses PhysGNNAQ with
    ``uncertainty='none'`` and zero physics alphas. The comparison isolates
    the effect of physics regularisation and quantile output.
    """
    from src.physgnnaq import PhysGNNAQ

    return PhysGNNAQ(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        gru_hidden=gru_hidden,
        num_layers=num_layers,
        dropout=dropout,
        uncertainty="none",
        conv_type="sage",
    )

