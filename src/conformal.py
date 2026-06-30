from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import load_constants

"""Mondrian conformal prediction for PhysGNN-AQ quantile outputs.

Conformal prediction turns heuristic quantile intervals into intervals with
empirical coverage guarantees on an exchangeable calibration set.  Because
stations and days are not exchangeable in space and time, we use Mondrian
binning (city × season) to restore approximate exchangeability within each bin.

Reference: Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction"
(2023).  We report empirical coverage by bin rather than claim a marginal
exchangeability guarantee.
"""


def _default_bins(df: pd.DataFrame) -> pd.Series:
    """Return Mondrian bins as ``city_season`` strings."""
    return df["city"].astype(str) + "_" + df["season"].astype(str)


def mondrian_conformal(
    calibration_df: pd.DataFrame,
    test_df: pd.DataFrame,
    alpha: float = 0.10,
    bin_fn: callable | None = None,
    min_bin_size: int | None = None,
) -> pd.DataFrame:
    """Recalibrate quantile predictions using Mondrian conformal prediction.

    Parameters
    ----------
    calibration_df:
        DataFrame with columns ``q05``, ``q50``, ``q95``, ``pm25``,
        ``city``, ``season``.
    test_df:
        DataFrame with the same columns as ``calibration_df`` (``pm25`` may be
        missing for true unmonitored locations).
    alpha:
        Miscoverage rate.  Default 0.10 gives a 90 % prediction interval.
    bin_fn:
        Function ``(df) -> Series`` assigning each row to a bin.  Defaults to
        ``city_season``.
    min_bin_size:
        Minimum calibration samples per bin.  Bins smaller than this fall back
        to the global calibration quantile.  Defaults to the value in
        ``frozen_constants.yaml`` (``uq.mondrian_min_bin``).

    Returns
    -------
    ``test_df`` with added columns ``q05_cal``, ``q95_cal`` and
    ``conformal_bin``.  For rows where ``pm25`` is present, ``coverage`` is
    also added.
    """
    cfg = load_constants().get("uq", {})
    if min_bin_size is None:
        min_bin_size = int(cfg.get("mondrian_min_bin", 50))
    if bin_fn is None:
        bin_fn = _default_bins

    required = {"q05", "q50", "q95", "city", "season"}
    for d, name in ((calibration_df, "calibration"), (test_df, "test")):
        missing = required - set(d.columns)
        if missing:
            raise ValueError(f"{name} missing required columns: {missing}")

    cal = calibration_df.copy()
    test = test_df.copy()

    cal["bin"] = bin_fn(cal)
    test["bin"] = bin_fn(test)

    # Non-conformity score: how far was the truth outside the nominal interval?
    cal["lower_gap"] = cal["q05"] - cal["pm25"]
    cal["upper_gap"] = cal["pm25"] - cal["q95"]
    cal["max_gap"] = np.maximum(cal["lower_gap"], cal["upper_gap"])

    # Global fallback quantile.
    global_q = np.quantile(cal["max_gap"].dropna(), 1 - alpha)

    # Per-bin quantile of the non-conformity score.
    bin_q: dict[str, float] = {}
    for b, grp in cal.groupby("bin"):
        if len(grp) >= min_bin_size:
            bin_q[b] = float(np.quantile(grp["max_gap"].dropna(), 1 - alpha))

    def _quantile(row: pd.Series) -> float:
        return bin_q.get(row["bin"], global_q)

    test["conformal_quantile"] = test.apply(_quantile, axis=1)
    test["q05_cal"] = test["q05"] - test["conformal_quantile"]
    test["q95_cal"] = test["q95"] + test["conformal_quantile"]
    # Ensure monotonicity after calibration.
    test["q05_cal"] = np.minimum(test["q05_cal"], test["q50"])
    test["q95_cal"] = np.maximum(test["q95_cal"], test["q50"])
    test["conformal_bin"] = test["bin"]

    if "pm25" in test.columns and test["pm25"].notna().any():
        test["coverage"] = (test["pm25"] >= test["q05_cal"]) & (
            test["pm25"] <= test["q95_cal"]
        )

    cal = cal.drop(columns=["bin", "lower_gap", "upper_gap", "max_gap"])
    test = test.drop(columns=["bin", "conformal_quantile"])
    return test


def coverage_by_strata(
    df: pd.DataFrame,
    strata: list[str] | None = None,
) -> pd.DataFrame:
    """Report empirical coverage and interval width by strata.

    Defaults to city, season, AOD-missing status, and station-distance quartile
    (if ``dist_to_nearest_train_km`` is present).
    """
    if strata is None:
        strata = ["city", "season"]
    if "aod_missing" in df.columns:
        strata = strata + ["aod_missing"]

    missing = [s for s in strata if s not in df.columns]
    if missing:
        raise ValueError(f"Strata columns missing: {missing}")
    if "coverage" not in df.columns:
        raise ValueError("df must contain a 'coverage' boolean column")

    return (
        df.groupby(strata)
        .agg(
            n=("coverage", "size"),
            picp=("coverage", "mean"),
            mpiw=("q95_cal", lambda s: (s - df.loc[s.index, "q05_cal"]).mean()),
        )
        .reset_index()
    )
