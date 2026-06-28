from __future__ import annotations
import numpy as np
import pandas as pd
from src.constants import load_constants
from src.utils import haversine_matrix
import hashlib

"""Feature matrix assembly: PM2.5 labels + Open-Meteo + AOD + GHSL static features."""






def load_usable_pm25(
    daily_path: str,
    table1_path: str,
) -> pd.DataFrame:
    """Load daily PM2.5 and keep only Gate-0 usable stations."""
    daily = pd.read_parquet(daily_path)
    table1 = pd.read_csv(table1_path)
    usable = table1[table1["usable"]][["city", "station_name"]].drop_duplicates()
    df = daily.merge(usable, on=["city", "station_name"], how="inner")
    df["date_ist"] = pd.to_datetime(df["date_ist"]).dt.date
    return df


def add_temporal_features(
    df: pd.DataFrame,
    season_map: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Add calendar, cyclical, and lag/rolling PM2.5 features."""
    df = df.copy()
    dates = pd.to_datetime(df["date_ist"])
    df["year"] = dates.dt.year
    df["month"] = dates.dt.month
    df["dayofweek"] = dates.dt.dayofweek
    df["dayofyear"] = dates.dt.dayofyear
    df["weekofyear"] = dates.dt.isocalendar().week.astype(int)

    # Cyclical encodings
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)

    if season_map is None:
        season_map = load_constants()["features"]["season_map"]
    df["season"] = df["month"].map(season_map)

    # Lag and rolling PM2.5 per station
    df = df.sort_values(["city", "station_name", "date_ist"])
    df["pm25_lag1"] = df.groupby(["city", "station_name"])["pm25"].shift(1)
    df["pm25_lag2"] = df.groupby(["city", "station_name"])["pm25"].shift(2)
    df["pm25_lag3"] = df.groupby(["city", "station_name"])["pm25"].shift(3)
    df["pm25_roll7_mean"] = (
        df.groupby(["city", "station_name"])["pm25"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    )
    return df


def impute_aod(
    df: pd.DataFrame,
    aod_col: str = "aod_550_mean",
    train_mask: pd.Series | None = None,
    spatial_k: int = 3,
    temporal_window: int = 3,
) -> pd.DataFrame:
    """Impute missing AOD using only train-fold stations.

    The imputation follows a leakage-safe fallback hierarchy:

    1. Median of up to ``spatial_k`` nearest train stations on the same date
       with valid AOD (haversine distance).
    2. If none, median of up to ``spatial_k`` nearest train stations within
       ``±temporal_window`` days.
    3. If still missing, city-month median from train rows.
    4. Final fallback: global train median.

    Returns
    -------
    DataFrame with the imputed ``aod_col`` and a boolean flag column
    ``<aod_col>_imputed`` indicating originally missing values.
    """
    df = df.copy()
    if "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError("impute_aod requires lat and lon columns")

    flag_col = f"{aod_col}_imputed"
    df[flag_col] = df[aod_col].isna()

    if train_mask is None:
        train_mask = pd.Series(True, index=df.index)

    df["_date"] = pd.to_datetime(df["date_ist"])
    df["_month"] = df["_date"].dt.to_period("M")

    # Station coordinate lookup for all rows (test targets may be unknown to train).
    stations = (
        df[["city", "station_name", "lat", "lon"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    stations["station_idx"] = stations.index
    # Per-city positional index: ``dist_mats[city]`` is NxN for that city only.
    stations["city_station_idx"] = stations.groupby("city").cumcount()
    df = df.merge(
        stations[["city", "station_name", "station_idx", "city_station_idx"]],
        on=["city", "station_name"],
        how="left",
    )

    train = df[train_mask].copy()
    train_valid = train[train[aod_col].notna()].copy()

    # Per-city haversine distance matrix indexed to ``city_station_idx``.
    dist_mats: dict[str, np.ndarray] = {}
    for city, grp in stations.groupby("city"):
        dist_mats[city] = haversine_matrix(grp[["lat", "lon"]].values)

    # Index train valid observations by (city, date) for fast lookups.
    train_by_city_date: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {}
    for (city, date), grp in train_valid.groupby(["city", "_date"]):
        train_by_city_date[(city, date)] = grp[["city_station_idx", aod_col]].copy()

    def _median_k_nearest(
        group: pd.DataFrame,
        candidates: pd.DataFrame,
        city: str,
    ) -> None:
        """Assign median of k-nearest candidate AOD values to ``df`` in-place."""
        if candidates.empty:
            return
        target_idx = group["city_station_idx"].values
        cand_idx = candidates["city_station_idx"].values
        cand_vals = candidates[aod_col].values
        dist = dist_mats[city][np.ix_(target_idx, cand_idx)]
        order = np.argsort(dist, axis=1)[:, :spatial_k]
        medians = np.median(cand_vals[order], axis=1)
        df.loc[group.index, aod_col] = medians

    # 1) Same-date nearest-train-station imputation.
    missing = df[df[aod_col].isna()].copy()
    if not missing.empty:
        for (city, date), group in missing.groupby(["city", "_date"]):
            key = (city, date)
            if key not in train_by_city_date:
                continue
            _median_k_nearest(group, train_by_city_date[key], city)

    # 2) Temporal-window nearest-train-station imputation.
    missing = df[df[aod_col].isna()].copy()
    if not missing.empty:
        for (city, date), group in missing.groupby(["city", "_date"]):
            dates = pd.date_range(
                date - pd.Timedelta(days=temporal_window),
                date + pd.Timedelta(days=temporal_window),
                freq="D",
            )
            frames = [
                train_by_city_date[(city, d)]
                for d in dates
                if (city, d) in train_by_city_date
            ]
            if not frames:
                continue
            window = pd.concat(frames, ignore_index=True)
            # Aggregate per station across the window to avoid duplicate counts.
            per_station = (
                window.groupby("city_station_idx")[aod_col].median().reset_index()
            )
            _median_k_nearest(group, per_station, city)

    # 3) City-month median from train rows.
    missing = df[df[aod_col].isna()].copy()
    if not missing.empty:
        city_month_median = train.groupby(["city", "_month"])[aod_col].median()
        fill = missing.set_index(["city", "_month"]).index.map(city_month_median)
        df.loc[missing.index, aod_col] = fill.values

    # 4) Global train median.
    global_median = train[aod_col].median()
    df[aod_col] = df[aod_col].fillna(global_median)

    df = df.drop(columns=["_date", "_month", "station_idx", "city_station_idx"])
    return df


def merge_features(
    pm25: pd.DataFrame,
    weather: pd.DataFrame,
    aod: pd.DataFrame,
    static: pd.DataFrame,
) -> pd.DataFrame:
    """Merge PM2.5 labels with weather, AOD, and static features (GHSL)."""
    weather = weather.rename(columns={"point_id": "station_name"})
    aod = aod.rename(columns={"point_id": "station_name"})
    static = static.rename(columns={"point_id": "station_name"})

    for d in (weather, aod):
        d["date_ist"] = pd.to_datetime(d["date_ist"]).dt.date

    # Weather/AOD files do not carry a city column; attach it from static station mapping.
    city_map = static[["city", "station_name"]].drop_duplicates()
    weather = weather.merge(city_map, on="station_name", how="left")
    aod = aod.merge(city_map, on="station_name", how="left")

    # Drop duplicate lat/lon early so the static file becomes the single source of truth.
    pm25 = pm25.drop(columns=["lat", "lon"], errors="ignore")
    weather = weather.drop(columns=["lat", "lon"], errors="ignore")
    aod = aod.drop(columns=["lat", "lon"], errors="ignore")

    df = pm25.merge(
        weather,
        on=["city", "station_name", "date_ist"],
        how="left",
        suffixes=("", "_weather"),
    )
    df = df.merge(
        aod[["city", "station_name", "date_ist", "aod_550_mean", "aod_550_count"]],
        on=["city", "station_name", "date_ist"],
        how="left",
    )
    # Keep lat/lon from static so leakage-safe spatial imputation can use them.
    static_cols = [c for c in static.columns if c not in ["city", "station_name"]]
    df = df.merge(
        static[["city", "station_name"] + static_cols],
        on=["city", "station_name"],
        how="left",
    )
    return df


def build_feature_matrix(
    daily_path: str,
    table1_path: str,
    weather_path: str,
    aod_path: str,
    static_path: str,
) -> pd.DataFrame:
    """Assemble the raw feature matrix for modeling.

    Imputation is intentionally **not** applied here; callers should run
    :func:`impute_aod` with a train-fold mask after adding CV columns.
    """
    pm25 = load_usable_pm25(daily_path, table1_path)
    weather = pd.read_parquet(weather_path)
    aod = pd.read_parquet(aod_path)
    static = pd.read_parquet(static_path)

    df = merge_features(pm25, weather, aod, static)
    df = add_temporal_features(df)
    return df

"""Cross-validation split helpers respecting station hash and temporal blocks."""





_CFG = load_constants()
_STATION_FOLD_SEED: int = _CFG["seed_global"]
_TEST_BLOCK_WEEKS: int = _CFG["cv"]["test_block_weeks"]
_EMBARGO_WEEKS: int = _CFG["cv"]["embargo_weeks"]


def hash_station_fold(
    df: pd.DataFrame,
    n_folds: int,
    station_col: str = "station_name",
    seed: int = _STATION_FOLD_SEED,
) -> pd.DataFrame:
    """Assign a fold to each row by hashing the station id.

    The hash is deterministic given ``seed`` and the station name.
    """
    df = df.copy()

    def _hash(name: str) -> int:
        h = hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()
        return int(h, 16) % n_folds

    df["station_fold"] = df[station_col].astype(str).apply(_hash)
    return df


def mark_test_blocks(
    df: pd.DataFrame,
    test_block_weeks: int = _TEST_BLOCK_WEEKS,
    embargo_weeks: int = _EMBARGO_WEEKS,
    date_col: str = "date_ist",
    station_col: str = "station_name",
) -> pd.DataFrame:
    """Mark the last ``test_block_weeks`` per station as test, with embargo.

    The grouping column is re-attached inside each group so that row order is
    preserved even when stations are interleaved in the input.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    original_columns = df.columns.tolist()

    df["split"] = "train"

    def _mark_station(group: pd.DataFrame, name: str) -> pd.DataFrame:
        group = group.copy()
        group[station_col] = name
        sorted_group = group.sort_values(date_col)
        max_date = sorted_group[date_col].max()
        test_start = max_date - pd.Timedelta(weeks=test_block_weeks)
        embargo_start = test_start - pd.Timedelta(weeks=embargo_weeks)

        test_mask = sorted_group[date_col] >= test_start
        embargo_mask = (sorted_group[date_col] >= embargo_start) & (~test_mask)

        sorted_group.loc[test_mask, "split"] = "test"
        sorted_group.loc[embargo_mask, "split"] = "embargo"
        # Restore the original row order within this station.
        return sorted_group.sort_index()

    for name, group in df.groupby(station_col, sort=False):
        marked = _mark_station(group, name)
        df.loc[group.index, marked.columns] = marked

    new_cols = [c for c in df.columns if c not in original_columns]
    df = df[original_columns + new_cols]
    df[date_col] = df[date_col].dt.date
    return df


def add_cv_columns(
    df: pd.DataFrame,
    n_folds: int,
    seed: int = _STATION_FOLD_SEED,
    test_block_weeks: int = _TEST_BLOCK_WEEKS,
    embargo_weeks: int = _EMBARGO_WEEKS,
) -> pd.DataFrame:
    """Add ``station_fold`` and ``split`` columns to the feature matrix."""
    df = hash_station_fold(df, n_folds=n_folds, seed=seed)
    df = mark_test_blocks(
        df,
        test_block_weeks=test_block_weeks,
        embargo_weeks=embargo_weeks,
    )
    return df



