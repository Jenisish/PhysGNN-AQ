from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from src.constants import load_constants
from src.utils import haversine_distance

"""Non-leaking feature engineering helpers for PhysGNN-AQ baselines."""






_PM25_LEAKAGE_PATTERN = re.compile(r"^pm25_(lag|roll)\d+")


def drop_target_leakage_features(
    df: pd.DataFrame, target_col: str = "pm25"
) -> tuple[pd.DataFrame, list[str]]:
    """Drop PM2.5-derived columns that would leak the target.

    Removes every column matching ``pm25_lag*`` or ``pm25_roll*``.  The
    ``target_col`` itself is preserved so callers can still model it.
    Returns the cleaned DataFrame and the list of dropped columns.
    """
    leakage_cols = [c for c in df.columns if _PM25_LEAKAGE_PATTERN.match(c)]
    df = df.drop(columns=leakage_cols)
    return df, leakage_cols


def add_lagged_features(
    df: pd.DataFrame,
    cols: list[str],
    lags: list[int] | tuple[int, ...] = (1,),
    group_col: str = "station_name",
    date_col: str = "date_ist",
) -> pd.DataFrame:
    """Add per-station lagged versions of ``cols`` without target leakage.

    Lags are computed per ``group_col`` (station) sorted by ``date_col``.
    Missing lag values at the start of each station series remain NaN and
    are imputed later in the modeling pipeline.
    """
    df = df.copy()
    required = [group_col, date_col] + list(cols)
    _has_columns(df, required)
    df = df.sort_values([group_col, date_col])
    for col in cols:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df.groupby(group_col, observed=True)[col].shift(lag)
    return df


def _has_columns(df: pd.DataFrame, cols: list[str]) -> bool:
    """Check that all required columns exist in the DataFrame."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    return True


def _load_city_centers() -> dict[str, tuple[float, float]]:
    """Load city centre coordinates from the frozen constants file."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    cfg = load_constants(cfg_path)
    return {
        city: (float(coords[0]), float(coords[1]))
        for city, coords in cfg["city_centers"].items()
    }


CITY_CENTERS = _load_city_centers()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Split-agnostic, non-leaking physics-informed feature engineering.

    Adds log transforms, pollutant-meteorology interactions, Fourier
    temporal terms, and static distance to city centre.  No target-derived
    columns are created.
    """
    df = df.copy()

    required = [
        "built_up_m2",
        "aod_550_mean",
        "rh_mean",
        "t2m_mean",
        "ws10_mean",
        "tp_sum",
        "blh_mean",
        "month",
        "weekofyear",
        "year",
        "lat",
        "lon",
        "city",
    ]
    _has_columns(df, required)

    # Log transforms (clip AOD at 0 to keep log1p well-defined)
    df["log_built_up"] = np.log1p(df["built_up_m2"])
    df["log_aod"] = np.log1p(df["aod_550_mean"].clip(lower=0))

    # Physics-guided interactions
    df["aod_x_rh"] = df["aod_550_mean"] * df["rh_mean"]
    df["aod_x_t2m"] = df["aod_550_mean"] * df["t2m_mean"]
    df["ws_x_rh"] = df["ws10_mean"] * df["rh_mean"]
    df["tp_x_rh"] = df["tp_sum"] * df["rh_mean"]
    df["blh_x_ws"] = df["blh_mean"] * df["ws10_mean"]

    # Core physics feature: AOD corrected for hygroscopic growth and BL dilution.
    # aod_rh_pbl_adj = aod * (1/(1 - RH/100))^0.6 / (BLH + 100)
    rh_fraction = df["rh_mean"].clip(upper=99.0) / 100.0
    df["aod_rh_pbl_adj"] = (
        df["aod_550_mean"]
        * (1.0 / (1.0 - rh_fraction)) ** 0.6
        / (df["blh_mean"].clip(lower=1.0) + 100.0)
    )

    # Fourier temporal terms
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["week_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52)

    # Static distance to city centre (no target leakage)
    df["dist_to_city_center_km"] = np.nan
    for city, (clat, clon) in CITY_CENTERS.items():
        mask = df["city"] == city
        df.loc[mask, "dist_to_city_center_km"] = haversine_distance(
            df.loc[mask, "lat"], df.loc[mask, "lon"], clat, clon
        )

    # City-time categorical interactions help the model learn city-specific
    # seasonal and yearly baselines without using the target.
    df["city_month"] = df["city"].astype(str) + "_" + df["month"].astype(str)
    df["city_year"] = df["city"].astype(str) + "_" + df["year"].astype(str)

    return df


def add_city_averages(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    keys: list[str] | tuple[str, ...] = ("city", "date_ist"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute city-day averages on ``train_df`` and merge onto both DataFrames.

    The mean is always computed from ``train_df`` only.  Merges use a left
    join so unseen key combinations in ``test_df`` remain NaN.
    """
    keys = list(keys)
    _has_columns(train_df, keys + cols)
    _has_columns(test_df, keys + cols)

    avgs = train_df.groupby(keys, observed=True)[cols].mean().reset_index()
    avgs = avgs.rename(columns={c: f"city_avg_{c}" for c in cols})

    train_aug = train_df.merge(avgs, on=keys, how="left")
    test_aug = test_df.merge(avgs, on=keys, how="left")
    return train_aug, test_aug


class CityAverageTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that adds train-only grouped averages.

    Optionally also adds anomalies (value minus grouped average) for a
    subset of columns.  Fitting stores only the grouped averages (plus
    global means for imputation), never the full training DataFrame,
    avoiding target retention and leakage.
    """

    def __init__(
        self,
        cols: list[str],
        keys: list[str] | tuple[str, ...] = ("city", "date_ist"),
        anomaly_cols: list[str] | None = None,
        prefix: str = "city_avg",
    ):
        # Store parameters exactly as passed for scikit-learn clone compatibility.
        self.cols = cols
        self.keys = keys
        self.anomaly_cols = anomaly_cols
        self.prefix = prefix

    def _avg_col(self, c: str) -> str:
        return f"{self.prefix}_{c}"

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "CityAverageTransformer":
        X = pd.DataFrame(X)
        cols = list(self.cols)
        keys = list(self.keys)
        anomaly_cols = list(self.anomaly_cols) if self.anomaly_cols is not None else []
        _has_columns(X, keys + cols)
        if anomaly_cols:
            _has_columns(X, anomaly_cols)

        self.avgs_ = X.groupby(keys, observed=True)[cols].mean().reset_index()
        self.avgs_ = self.avgs_.rename(columns={c: self._avg_col(c) for c in cols})
        self.global_means_ = X[cols].mean()

        if anomaly_cols:
            self.anomaly_avgs_ = (
                X.groupby(keys, observed=True)[anomaly_cols].mean().reset_index()
            )
            self.anomaly_avgs_ = self.anomaly_avgs_.rename(
                columns={c: self._avg_col(c) for c in anomaly_cols}
            )
            self.anomaly_global_means_ = X[anomaly_cols].mean()
        else:
            self.anomaly_avgs_ = None
            self.anomaly_global_means_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X)
        cols = list(self.cols)
        keys = list(self.keys)
        anomaly_cols = list(self.anomaly_cols) if self.anomaly_cols is not None else []
        _has_columns(X, keys + cols)

        X_aug = X.merge(self.avgs_, on=keys, how="left")
        for c in cols:
            col = self._avg_col(c)
            if col in X_aug.columns:
                X_aug[col] = X_aug[col].fillna(self.global_means_[c])

        if anomaly_cols:
            _has_columns(X, anomaly_cols)
            tmp = X.merge(self.anomaly_avgs_, on=keys, how="left")
            for c in anomaly_cols:
                avg_col = self._avg_col(c)
                tmp[avg_col] = tmp[avg_col].fillna(self.anomaly_global_means_[c])
                X_aug[f"city_anom_{c}"] = X_aug[c] - tmp[avg_col]

        return X_aug

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        out = list(input_features) if input_features is not None else []
        out.extend(self._avg_col(c) for c in self.cols)
        if self.anomaly_cols:
            out.extend(f"city_anom_{c}" for c in self.anomaly_cols)
        return np.array(out, dtype=object)
