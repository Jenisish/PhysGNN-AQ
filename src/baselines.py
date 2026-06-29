from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

"""Strong tabular baselines for PhysGNN-AQ.

Wraps XGBoost, LightGBM and CatBoost in scikit-learn compatible estimators so
that they can be plugged into the same CV harness.  LightGBM and CatBoost are
optional dependencies.
"""


def _has_lightgbm() -> bool:
    try:
        import lightgbm as lgb  # noqa: F401
        return True
    except ImportError:
        return False


def _has_catboost() -> bool:
    try:
        import catboost as cb  # noqa: F401
        return True
    except ImportError:
        return False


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
        from xgboost import XGBRegressor
        import xgboost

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
        self.model_ = XGBRegressor(**params)
        self.model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


class LightGBMQuantileRegressor(BaseEstimator, RegressorMixin):
    """LightGBM regressor with optional quantile objective."""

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
        if not _has_lightgbm():
            raise ImportError("LightGBMQuantileRegressor requires lightgbm. Install: pip install lightgbm")
        self.quantile = quantile
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "LightGBMQuantileRegressor":
        import lightgbm as lgb

        objective = "regression" if self.quantile is None else "quantile"
        params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "verbosity": -1,
        }
        if self.quantile is not None:
            params["alpha"] = self.quantile
        self.model_ = lgb.LGBMRegressor(objective=objective, **params)
        self.model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


class CatBoostQuantileRegressor(BaseEstimator, RegressorMixin):
    """CatBoost regressor with optional quantile loss."""

    def __init__(
        self,
        quantile: float | None = None,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        random_state: int = 42,
        verbose: bool = False,
    ):
        if not _has_catboost():
            raise ImportError("CatBoostQuantileRegressor requires catboost. Install: pip install catboost")
        self.quantile = quantile
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "CatBoostQuantileRegressor":
        from catboost import CatBoostRegressor, Pool

        loss_function = "RMSE" if self.quantile is None else f"Quantile:alpha={self.quantile}"
        self.model_ = CatBoostRegressor(
            loss_function=loss_function,
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            random_seed=self.random_state,
            verbose=int(self.verbose),
        )
        self.model_.fit(Pool(X, y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def build_quantile_pipeline(
    model_name: str = "xgboost",
    quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
    **kwargs: Any,
) -> list[Pipeline]:
    """Return a list of scikit-learn pipelines, one per quantile.

    Useful for producing (q05, q50, q95) predictions from a tabular baseline
    without leaking target information.
    """
    mapping = {
        "xgboost": XGBoostQuantileRegressor,
        "lightgbm": LightGBMQuantileRegressor,
        "catboost": CatBoostQuantileRegressor,
    }
    if model_name not in mapping:
        raise ValueError(f"Unknown model_name '{model_name}'. Choose from {list(mapping)}")

    pipelines = []
    for q in quantiles:
        reg = mapping[model_name](quantile=q, **kwargs)
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", reg)])
        pipelines.append(pipe)
    return pipelines
