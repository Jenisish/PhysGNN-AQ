"""Tests for audit and gate helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from src.gates import (
    assert_registry_totals_positive,
    gate0_check,
    gate1_check,
    gate2_check,
    join_location_coords,
    openaq_coverage,
    usable_station_mask,
)
from src.utils import add_local_date, hourly_to_valid_daily


def constants(cities=None):
    return {
        "study": {
            "cities": cities or ["Delhi", "Mumbai", "Pune"],
            "start_date": "2023-01-01",
            "end_date": "2024-12-31",
        },
        "label": {
            "daily_valid_min_hours": 18,
            "usable_station": {
                "min_valid_days": 250,
                "max_missing_pct": 0.50,
                "max_drift_segment_days": 30,
                "require_valid_coords": True,
            },
        },
        "gate0": {
            "coverage_min": 0.70,
            "coverage_basis": "cpcb_registry_station_count",
            "usable_stations_per_city_min": 5,
        },
        "gate1": {
            "aod_valid_min": 0.55,
        },
    }


def _daily_station(city="Delhi", location_id="loc1", sensor_id="s1", n_days=300):
    dates = pd.date_range("2023-01-01", periods=n_days).date
    return pd.DataFrame(
        {
            "city": [city] * n_days,
            "location_id": [location_id] * n_days,
            "sensor_id": [sensor_id] * n_days,
            "location_name": ["name"] * n_days,
            "lat": [28.6] * n_days,
            "lon": [77.2] * n_days,
            "timezone": ["Asia/Kolkata"] * n_days,
            "date_ist": dates,
            "pm25": [42.0] * n_days,
        }
    )


def test_hourly_to_daily_requires_18_hours_per_ist_date():
    base = pd.Timestamp("2023-01-01T00:00:00Z")
    rows = []
    for hour in range(17):
        rows.append(
            {
                "city": "Delhi",
                "location_id": "loc1",
                "sensor_id": "s1",
                "datetime_utc": base + pd.Timedelta(hours=hour),
                "pm25": 40.0,
            }
        )
    hourly = add_local_date(pd.DataFrame(rows))
    assert hourly_to_valid_daily(hourly, min_hours=18).empty

    hourly_18 = add_local_date(
        pd.DataFrame(
            rows
            + [
                {
                    "city": "Delhi",
                    "location_id": "loc1",
                    "sensor_id": "s1",
                    "datetime_utc": base + pd.Timedelta(hours=17),
                    "pm25": 40.0,
                }
            ]
        )
    )
    assert len(hourly_to_valid_daily(hourly_18, min_hours=18)) == 1


def test_usable_station_predicate_true_when_all_criteria_hold():
    table = usable_station_mask(_daily_station(n_days=400), constants(["Delhi"]))
    assert bool(table["usable"].iloc[0]) is True


def test_usable_station_predicate_false_when_few_days():
    table = usable_station_mask(_daily_station(n_days=100), constants(["Delhi"]))
    assert bool(table["usable"].iloc[0]) is False


def test_missing_pct_uses_operational_window_not_full_study_period():
    start = pd.Timestamp("2023-06-01").date()
    n_days = 250
    dates = pd.date_range(start, periods=n_days).date
    df = pd.DataFrame(
        {
            "city": ["Delhi"] * n_days,
            "location_id": ["loc1"] * n_days,
            "sensor_id": ["s1"] * n_days,
            "lat": [28.6] * n_days,
            "lon": [77.2] * n_days,
            "date_ist": dates,
            "pm25": [42.0] * n_days,
        }
    )
    table = usable_station_mask(df, constants(["Delhi"]))
    assert bool(table["usable"].iloc[0]) is True
    assert table["missing_pct"].iloc[0] < 0.01


def test_coverage_counts_found_not_only_usable():
    table1 = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Mumbai"],
            "location_id": ["d1", "d2", "m1"],
            "sensor_id": ["s1", "s2", "s3"],
            "usable": [True, False, True],
        }
    )
    registry = pd.DataFrame({"city": ["Delhi", "Mumbai"], "total": [4, 2]})
    coverage = openaq_coverage(table1, registry)
    got = dict(zip(coverage["city"], coverage["coverage"], strict=False))
    got_raw = dict(zip(coverage["city"], coverage["coverage_raw"], strict=False))
    assert got["Delhi"] == 0.5
    assert got["Mumbai"] == 0.5
    assert got_raw["Delhi"] == 0.5
    assert got_raw["Mumbai"] == 0.5


def test_coverage_raw_exceeds_clipped_when_above_registry_total():
    table1 = pd.DataFrame(
        {
            "city": ["Pune"] * 3,
            "location_id": ["p1", "p2", "p3"],
            "sensor_id": ["s1", "s2", "s3"],
            "usable": [True, True, True],
        }
    )
    registry = pd.DataFrame({"city": ["Pune"], "total": [2]})
    coverage = openaq_coverage(table1, registry)
    assert coverage["coverage_raw"].iloc[0] == 1.5
    assert coverage["coverage"].iloc[0] == 1.0


def test_gate0_fails_if_any_city_has_fewer_than_5_usable_stations():
    rows = []
    for city, count in {"Delhi": 5, "Mumbai": 4, "Pune": 5}.items():
        for i in range(count):
            rows.append(
                {
                    "city": city,
                    "location_id": f"{city}-{i}",
                    "sensor_id": f"s-{city}-{i}",
                    "usable": True,
                }
            )
    table1 = pd.DataFrame(rows)
    coverage = pd.DataFrame(
        {
            "city": ["Delhi", "Mumbai", "Pune"],
            "coverage": [0.8, 0.8, 0.8],
            "total": [6, 5, 6],
            "openaq_locations_found": [5, 4, 5],
        }
    )
    result = gate0_check(table1, coverage, constants())
    assert result["passed"] is False
    assert any("Mumbai" in reason for reason in result["reasons"])


def test_gate_json_has_thresholds_observed_decision_and_reasons():
    table1 = pd.DataFrame(
        {
            "city": ["Delhi"] * 5,
            "location_id": [f"d{i}" for i in range(5)],
            "sensor_id": [f"s{i}" for i in range(5)],
            "usable": [True] * 5,
        }
    )
    coverage = pd.DataFrame(
        {
            "city": ["Delhi"],
            "coverage": [0.8],
            "total": [6],
            "openaq_locations_found": [5],
        }
    )
    result = gate0_check(table1, coverage, constants(["Delhi"]))
    assert result["passed"] is True
    assert "thresholds" in result
    assert "observed" in result
    assert "reasons" in result


def test_join_location_coords_populates_lat_lon():
    daily = pd.DataFrame(
        {
            "city": ["Delhi"],
            "location_id": ["loc1"],
            "sensor_id": ["s1"],
            "date_ist": [pd.Timestamp("2023-01-01").date()],
            "pm25": [42.0],
        }
    )
    locations = pd.DataFrame(
        {
            "location_id": ["loc1"],
            "lat": [28.6],
            "lon": [77.2],
        }
    )
    out = join_location_coords(daily, locations)
    assert out["lat"].iloc[0] == 28.6
    assert out["lon"].iloc[0] == 77.2


def test_registry_totals_positive_raises_on_zero_totals():
    registry = pd.DataFrame({"city": ["Delhi"], "total": [0]})
    with pytest.raises(ValueError):
        assert_registry_totals_positive(registry)


def test_gate0_warns_when_coverage_raw_exceeds_one():
    table1 = pd.DataFrame(
        {
            "city": ["Delhi"] * 5,
            "location_id": [f"d{i}" for i in range(5)],
            "sensor_id": [f"s{i}" for i in range(5)],
            "usable": [True] * 5,
        }
    )
    coverage = pd.DataFrame(
        {
            "city": ["Delhi"],
            "coverage": [1.0],
            "coverage_raw": [1.25],
            "total": [4],
        }
    )
    result = gate0_check(table1, coverage, constants(["Delhi"]))
    assert result["passed"] is True
    assert any("1.250" in w for w in result["warnings"])


def test_gate1_passes_when_aod_coverage_is_high():
    daily = pd.DataFrame(
        {
            "city": ["Delhi"] * 100,
            "aod_550_mean": [0.5] * 95 + [None] * 5,
        }
    )
    result = gate1_check(daily, constants(["Delhi"]))
    assert result["passed"] is True
    assert result["observed"]["cities"]["Delhi"]["aod_valid_fraction"] == 0.95


def test_gate1_fails_when_aod_coverage_is_low():
    daily = pd.DataFrame(
        {
            "city": ["Delhi"] * 100,
            "aod_missing": [True] * 60 + [False] * 40,
        }
    )
    result = gate1_check(daily, constants(["Delhi"]))
    assert result["passed"] is False
    assert any("Delhi" in reason for reason in result["reasons"])


# ── Gate 2 tests ────────────────────────────────────────────────────────────────


def _gate2_constants(r2_min=0.60, refeature_min=0.50):
    return {
        "gate3": {
            "xgboost_r2_min": r2_min,
            "refeature_r2_min": refeature_min,
            "max_refeature_tries": 2,
        },
    }


def test_gate2_passes_above_threshold():
    folds = [{"r2": 0.70}, {"r2": 0.65}, {"r2": 0.72}]
    result = gate2_check(folds, _gate2_constants())
    assert result["passed"] is True
    assert result["action"] == "proceed"
    assert result["mean_r2"] > 0.60


def test_gate2_refeature_between_thresholds():
    folds = [{"r2": 0.55}, {"r2": 0.52}, {"r2": 0.54}]
    result = gate2_check(folds, _gate2_constants())
    assert result["passed"] is False
    assert result["action"] == "refeature"
    assert 0.50 <= result["mean_r2"] < 0.60


def test_gate2_stop_below_minimum():
    folds = [{"r2": 0.30}, {"r2": 0.25}, {"r2": 0.20}]
    result = gate2_check(folds, _gate2_constants())
    assert result["passed"] is False
    assert result["action"] == "stop_redesign"
    assert result["mean_r2"] < 0.50

