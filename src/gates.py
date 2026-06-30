from __future__ import annotations

from typing import Any

import pandas as pd

"""Audit and gate helpers for Week-1 data audit.

Works with both the OpenAQ-derived schema (city, location_id, sensor_id)
and the CPCB opencity schema (city, station_name). The group keys and the
station identifier used for coverage are inferred from the available columns.
"""





def _station_id_col(daily: pd.DataFrame) -> str:
    if "station_name" in daily.columns:
        return "station_name"
    if "location_id" in daily.columns:
        return "location_id"
    raise ValueError("daily must contain 'station_name' or 'location_id'")


def _group_keys(daily: pd.DataFrame) -> list[str]:
    base = ["city"]
    if "station_name" in daily.columns:
        base.append("station_name")
    else:
        for col in ["location_id", "sensor_id"]:
            if col in daily.columns:
                base.append(col)
    return base


def assert_registry_totals_positive(registry: pd.DataFrame) -> None:
    """Guard against placeholder registry counts that would break coverage."""
    if not {"city", "total"}.issubset(registry.columns):
        raise ValueError("registry must contain columns: city, total")
    if (registry["total"] <= 0).any():
        raise ValueError("Populate real CPCB registry counts (>0) before Gate 0.")


def join_location_coords(daily: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    """Join lat/lon from the locations table if daily does not already have them."""
    if {"lat", "lon"}.issubset(daily.columns) and daily["lat"].notna().any():
        return daily

    id_col = _station_id_col(daily)
    if id_col not in locations.columns or not {"lat", "lon"}.issubset(locations.columns):
        raise ValueError(f"locations must contain {id_col}, lat, lon")

    coords = locations[[id_col, "lat", "lon"]].drop_duplicates(id_col)
    out = daily.drop(columns=["lat", "lon"], errors="ignore").merge(
        coords, on=id_col, how="left"
    )
    return out


def usable_station_mask(daily: pd.DataFrame, constants: dict[str, Any]) -> pd.DataFrame:
    """Return Table-1 station inventory with the frozen usable-station predicate."""
    group_keys = _group_keys(daily)
    if "date_ist" not in daily.columns:
        raise ValueError("daily is missing required column: date_ist")

    meta_cols = ["location_name", "lat", "lon", "timezone"]
    agg: dict[str, Any] = {"date_ist": "nunique"}
    for col in meta_cols:
        if col in daily.columns:
            agg[col] = "first"

    span = (
        daily.groupby(group_keys, dropna=False)["date_ist"]
        .agg(first_day="min", last_day="max")
        .reset_index()
    )

    table = (
        daily.groupby(group_keys, dropna=False)
        .agg(agg)
        .rename(columns={"date_ist": "valid_days"})
        .reset_index()
        .merge(span, on=group_keys, how="left")
    )

    span_days = (table["last_day"] - table["first_day"]).apply(lambda x: x.days) + 1
    span_days = span_days.clip(lower=1)
    table["missing_pct"] = 1 - table["valid_days"] / span_days

    crit = constants["label"]["usable_station"]
    has_coords = pd.Series(True, index=table.index)
    if crit.get("require_valid_coords", True):
        has_coords = table["lat"].notna() & table["lon"].notna()

    drift_ok = pd.Series(True, index=table.index)
    if "max_drift_segment_days" in table.columns:
        drift_ok = table["max_drift_segment_days"] <= crit["max_drift_segment_days"]

    table["usable"] = (
        (table["valid_days"] >= crit["min_valid_days"])
        & (table["missing_pct"] < crit["max_missing_pct"])
        & has_coords
        & drift_ok
    )

    ordered = group_keys + [
        "location_name",
        "lat",
        "lon",
        "valid_days",
        "first_day",
        "last_day",
        "missing_pct",
        "usable",
    ]
    return (
        table[[c for c in ordered if c in table.columns]]
        .sort_values(group_keys)
        .reset_index(drop=True)
    )


def openaq_coverage(
    table1: pd.DataFrame, registry: pd.DataFrame, clip_max: float = 1.0
) -> pd.DataFrame:
    """Coverage = unique stations found divided by CPCB registry station count.

    Returns both the raw ratio and the clipped ratio used for the gate decision.
    """
    assert_registry_totals_positive(registry)
    id_col = "station_name" if "station_name" in table1.columns else "location_id"
    found = (
        table1.groupby("city")[id_col]
        .nunique()
        .rename("stations_found")
        .reset_index()
    )
    coverage = registry[["city", "total"]].merge(found, on="city", how="left")
    coverage["stations_found"] = coverage["stations_found"].fillna(0).astype(int)
    coverage["coverage_raw"] = coverage["stations_found"] / coverage["total"]
    coverage["coverage"] = coverage["coverage_raw"].clip(upper=clip_max)
    return (
        coverage[["city", "total", "stations_found", "coverage_raw", "coverage"]]
        .sort_values("city")
        .reset_index(drop=True)
    )


def gate0_check(
    table1: pd.DataFrame,
    coverage: pd.DataFrame,
    constants: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic per-city Gate 0 decision with observed values and reasons."""
    cities = constants["study"]["cities"]
    min_valid_days = constants["label"]["usable_station"]["min_valid_days"]
    required_usable_per_city = constants["gate0"]["usable_stations_per_city_min"]
    coverage_min = constants["gate0"]["coverage_min"]
    id_col = "station_name" if "station_name" in table1.columns else "location_id"

    reasons: list[str] = []
    observed: dict[str, Any] = {"cities": {}}

    usable_counts = (
        table1[table1["usable"]].groupby("city")[id_col].nunique().to_dict()
    )
    coverage_by_city = dict(zip(coverage["city"], coverage["coverage"], strict=False))
    coverage_raw_by_city = dict(
        zip(
            coverage["city"],
            coverage["coverage_raw"] if "coverage_raw" in coverage.columns else coverage["coverage"],
            strict=False,
        )
    )

    for city in cities:
        n_usable = int(usable_counts.get(city, 0))
        city_coverage = float(coverage_by_city.get(city, 0.0))
        city_coverage_raw = float(coverage_raw_by_city.get(city, 0.0))
        observed["cities"][city] = {
            "usable_stations": n_usable,
            "coverage_raw": city_coverage_raw,
            "coverage": city_coverage,
        }
        if n_usable < required_usable_per_city:
            reasons.append(
                f"{city}: usable stations {n_usable} < {required_usable_per_city}"
            )
        if city_coverage < coverage_min:
            reasons.append(
                f"{city}: coverage {city_coverage:.3f} < {coverage_min:.3f}"
            )

    # Non-fatal warning when raw coverage exceeds 1.0 (stale registry totals).
    warnings: list[str] = []
    for city in cities:
        city_coverage_raw = float(coverage_raw_by_city.get(city, 0.0))
        if city_coverage_raw > 1.0:
            warnings.append(
                f"{city}: raw coverage {city_coverage_raw:.3f} > 1.0; "
                "registry total may be stale and was clipped for the gate decision."
            )

    return {
        "gate": 0,
        "passed": len(reasons) == 0,
        "thresholds": {
            "usable_stations_per_city_min": required_usable_per_city,
            "valid_days_per_station_min": min_valid_days,
            "coverage_min": coverage_min,
            "coverage_clip_max": constants["gate0"].get("coverage_clip_max", 1.0),
            "coverage_basis": constants["gate0"]["coverage_basis"],
        },
        "observed": observed,
        "coverage": coverage.to_dict(orient="records"),
        "warnings": warnings,
        "reasons": reasons,
    }


def gate1_check(
    daily: pd.DataFrame,
    constants: dict[str, Any],
    aod_col: str = "aod_550_mean",
) -> dict[str, Any]:
    """Gate 1: is satellite AOD usable after gap-fill?

    Coverage is computed as ``1 - mean(aod_missing)`` per city and overall.
    The gate passes if every study city and the overall mean are above the
    configured threshold.
    """
    cities = constants["study"]["cities"]
    aod_valid_min = constants["gate1"]["aod_valid_min"]

    if "aod_missing" not in daily.columns:
        if aod_col in daily.columns:
            daily = daily.copy()
            daily["aod_missing"] = daily[aod_col].isna()
        else:
            raise ValueError(f"daily must contain '{aod_col}' or 'aod_missing'")

    reasons: list[str] = []
    observed: dict[str, Any] = {"cities": {}}

    overall_coverage = float(1.0 - daily["aod_missing"].mean())
    observed["overall"] = {"aod_valid_fraction": overall_coverage}
    if overall_coverage < aod_valid_min:
        reasons.append(
            f"overall AOD valid fraction {overall_coverage:.3f} < {aod_valid_min:.3f}"
        )

    for city in cities:
        city_df = daily[daily["city"] == city]
        if city_df.empty:
            coverage = 0.0
        else:
            coverage = float(1.0 - city_df["aod_missing"].mean())
        observed["cities"][city] = {"aod_valid_fraction": coverage}
        if coverage < aod_valid_min:
            reasons.append(
                f"{city}: AOD valid fraction {coverage:.3f} < {aod_valid_min:.3f}"
            )

    return {
        "gate": 1,
        "passed": len(reasons) == 0,
        "thresholds": {"aod_valid_min": aod_valid_min},
        "observed": observed,
        "reasons": reasons,
    }


def gate2_check(
    fold_metrics: list[dict[str, Any]],
    constants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate 2: Does XGBoost leave-station-out R² meet the signal threshold?

    Parameters
    ----------
    fold_metrics:
        List of dicts with at least ``r2`` per fold.
    constants:
        Frozen constants dict.  Loaded automatically if ``None``.

    Returns
    -------
    dict with ``gate``, ``passed``, ``mean_r2``, ``threshold``,
    ``action`` (``'proceed'`` | ``'refeature'`` | ``'stop_redesign'``),
    and ``reasons``.
    """
    if constants is None:
        from src.constants import load_constants
        constants = load_constants()

    gate_cfg = constants.get("gate3", constants.get("gate2", {}))
    threshold = float(gate_cfg.get("xgboost_r2_min", 0.60))
    refeature_min = float(gate_cfg.get("refeature_r2_min", 0.50))
    max_refeature_tries = int(gate_cfg.get("max_refeature_tries", 2))

    r2_values = [m["r2"] for m in fold_metrics]
    mean_r2 = float(sum(r2_values) / len(r2_values)) if r2_values else 0.0

    reasons: list[str] = []
    if mean_r2 >= threshold:
        action = "proceed"
        passed = True
    elif mean_r2 >= refeature_min:
        action = "refeature"
        passed = False
        reasons.append(
            f"Mean R² {mean_r2:.4f} is between refeature threshold "
            f"{refeature_min:.2f} and pass threshold {threshold:.2f}. "
            f"Re-engineer features (max {max_refeature_tries} tries)."
        )
    else:
        action = "stop_redesign"
        passed = False
        reasons.append(
            f"Mean R² {mean_r2:.4f} < {refeature_min:.2f}. "
            f"Fundamental signal issue — redesign feature pipeline."
        )

    return {
        "gate": 2,
        "passed": passed,
        "mean_r2": mean_r2,
        "threshold": threshold,
        "refeature_min": refeature_min,
        "action": action,
        "fold_r2": r2_values,
        "reasons": reasons,
    }

