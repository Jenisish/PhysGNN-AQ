from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import EARTH_RADIUS_KM, LABEL_DAILY_VALID_MIN_HOURS

"""Shared vectorized haversine distance helper."""





def haversine_distance(
    lat1: np.ndarray | pd.Series | float,
    lon1: np.ndarray | pd.Series | float,
    lat2: np.ndarray | pd.Series | float,
    lon2: np.ndarray | pd.Series | float,
    earth_radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray | pd.Series | float:
    """Vectorized haversine distance in kilometres.

    Parameters
    ----------
    lat1, lon1, lat2, lon2:
        Latitudes/longitudes in degrees. Arrays and scalars are broadcast
        against each other.
    earth_radius_km:
        Earth radius in kilometres. Defaults to the value configured in
        ``configs/frozen_constants.yaml``.

    Returns
    -------
    Distance in kilometres, preserving the input container type where possible.
    """
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2 * earth_radius_km * np.arcsin(np.sqrt(a))


def haversine_matrix(lat_lon: np.ndarray, earth_radius_km: float = EARTH_RADIUS_KM) -> np.ndarray:
    """Return an NxN haversine distance matrix (km) for lat/lon in degrees.

    Parameters
    ----------
    lat_lon:
        Array of shape ``[N, 2]`` with columns ``[lat, lon]`` in degrees.
    earth_radius_km:
        Earth radius in kilometres. Defaults to the configured value.

    Returns
    -------
    Distance matrix of shape ``[N, N]`` in kilometres.
    """
    coords = np.radians(lat_lon)
    lat = coords[:, 0]
    lon = coords[:, 1]
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    )
    return earth_radius_km * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

"""Time/date helpers for UTC/IST alignment."""





def add_local_date(
    df: pd.DataFrame,
    datetime_col: str = "datetime_utc",
    date_col: str = "date_ist",
    timezone: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """Return a copy with an IST/local calendar-date column derived from UTC."""
    out = df.copy()
    out[datetime_col] = pd.to_datetime(out[datetime_col], utc=True)
    out[date_col] = out[datetime_col].dt.tz_convert(timezone).dt.date
    return out


def aod_rh_pbl_adjustment(
    aod: np.ndarray | pd.Series,
    rh: np.ndarray | pd.Series,
    blh: np.ndarray | pd.Series,
) -> np.ndarray | pd.Series:
    """AOD corrected for hygroscopic growth and boundary-layer dilution.

    Proxy formula: ``aod * (1 / (1 - RH/100))^0.6 / (BLH + 100)``.
    RH is clipped at 99 % and BLH at 1 m to avoid division by zero.
    """
    rh_fraction = np.asarray(rh).clip(max=99.0) / 100.0
    blh_safe = np.asarray(blh).clip(min=1.0)
    return np.asarray(aod) * (1.0 / (1.0 - rh_fraction)) ** 0.6 / (blh_safe + 100.0)


def hourly_to_valid_daily(
    hourly: pd.DataFrame,
    min_hours: int = LABEL_DAILY_VALID_MIN_HOURS,
    value_col: str = "pm25",
    date_col: str = "date_ist",
) -> pd.DataFrame:
    """Aggregate hourly PM2.5 to daily means only for dates with enough rows.

    Groups by whichever station identifiers are present: OpenAQ uses
    (city, location_id, sensor_id); CPCB CSVs use (city, station_name).
    """
    base_keys = ["city"]
    if "station_name" in hourly.columns:
        base_keys.append("station_name")
    else:
        for col in ["location_id", "sensor_id"]:
            if col in hourly.columns:
                base_keys.append(col)
    group_keys = base_keys + [date_col]
    meta_cols = ["location_id", "sensor_id", "location_name", "lat", "lon", "timezone"]
    available_meta = [c for c in meta_cols if c in hourly.columns and c not in group_keys]

    counts = hourly.groupby(group_keys, dropna=False).size().reset_index(name="n_hours")
    valid_keys = counts[counts["n_hours"] >= min_hours][group_keys + ["n_hours"]]
    valid_hourly = hourly.merge(valid_keys, on=group_keys, how="inner")

    agg = {value_col: "mean", "n_hours": "first"}
    for c in available_meta:
        agg[c] = "first"

    daily = valid_hourly.groupby(group_keys, dropna=False).agg(agg).reset_index()
    return daily
