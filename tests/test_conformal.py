"""Tests for Mondrian conformal prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.conformal import mondrian_conformal, coverage_by_strata


def _make_calibration_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    q50 = rng.uniform(50, 80, size=n)
    half_width_low = rng.uniform(10, 30, size=n)
    half_width_high = rng.uniform(10, 30, size=n)
    df = pd.DataFrame(
        {
            "city": rng.choice(["Delhi", "Mumbai"], size=n),
            "season": rng.choice(["winter", "monsoon"], size=n),
            "q05": q50 - half_width_low,
            "q50": q50,
            "q95": q50 + half_width_high,
            "pm25": rng.uniform(40, 110, size=n),
        }
    )
    return df


def test_mondrian_conformal_produces_calibrated_intervals():
    cal = _make_calibration_df(400)
    test = _make_calibration_df(100, seed=1)
    out = mondrian_conformal(cal, test, alpha=0.10)
    assert "q05_cal" in out.columns
    assert "q95_cal" in out.columns
    assert "coverage" in out.columns
    # Calibrated intervals should be at least as wide as nominal.
    assert (out["q95_cal"] - out["q05_cal"] >= out["q95"] - out["q05"]).all()


def test_mondrian_conformal_bins_are_city_season():
    cal = _make_calibration_df(200)
    test = pd.DataFrame(
        {
            "city": ["Delhi"],
            "season": ["winter"],
            "q05": [30.0],
            "q50": [60.0],
            "q95": [100.0],
        }
    )
    out = mondrian_conformal(cal, test, alpha=0.10)
    assert out["conformal_bin"].iloc[0] == "Delhi_winter"


def test_mondrian_conformal_raises_on_missing_columns():
    cal = _make_calibration_df(50)
    test = pd.DataFrame({"city": ["Delhi"], "season": ["winter"]})
    with pytest.raises(ValueError):
        mondrian_conformal(cal, test)


def test_coverage_by_strata_reports_city_season():
    df = _make_calibration_df(100)
    df["q05_cal"] = df["q05"] - 5
    df["q95_cal"] = df["q95"] + 5
    df["coverage"] = (df["pm25"] >= df["q05_cal"]) & (df["pm25"] <= df["q95_cal"])
    report = coverage_by_strata(df)
    assert set(report.columns) >= {"city", "season", "n", "picp", "mpiw"}
    assert len(report) <= 4
