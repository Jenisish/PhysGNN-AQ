from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""Plotting helpers for PhysGNN-AQ thesis outputs."""


def _test_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["split"] == "test"].copy()


def _regression_metrics(df: pd.DataFrame) -> dict[str, float]:
    y = df["pm25"].values
    yhat = df["q50"].values
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
        "mae": float(mean_absolute_error(y, yhat)),
        "r2": float(r2_score(y, yhat)),
    }


def save_all_figures(
    baseline_df: pd.DataFrame,
    gnn_df: pd.DataFrame,
    conformal_df: pd.DataFrame | None = None,
    output_dir: str | Path = "reports/figures",
) -> list[Path]:
    """Generate and save the four core manuscript figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    paths.append(_baseline_comparison(gnn_df, baseline_df, output_dir / "fig1_baseline_comparison.png"))
    paths.append(_observed_vs_predicted(gnn_df, output_dir / "fig2_observed_vs_predicted.png"))
    paths.append(_time_series_with_interval(gnn_df, output_dir / "fig3_time_series_interval.png"))
    if conformal_df is not None and not conformal_df.empty:
        paths.append(_calibration_by_strata(conformal_df, output_dir / "fig4_calibration_by_strata.png"))
    return paths


def _baseline_comparison(
    gnn_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    path: Path,
) -> Path:
    gnn_test = _test_rows(gnn_df)
    base_test = _test_rows(baseline_df)
    gnn_m = _regression_metrics(gnn_test)
    base_m = _regression_metrics(base_test)

    data = pd.DataFrame({
        "model": ["XGBoost", "PhysGNN"],
        "RMSE": [base_m["rmse"], gnn_m["rmse"]],
        "R2": [base_m["r2"], gnn_m["r2"]],
    })

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.barplot(data=data, x="model", y="RMSE", ax=axes[0])
    axes[0].set_title("Test RMSE")
    axes[0].set_ylabel("µg/m³")
    sns.barplot(data=data, x="model", y="R2", ax=axes[1])
    axes[1].set_title("Test R²")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _observed_vs_predicted(df: pd.DataFrame, path: Path) -> Path:
    test = _test_rows(df)
    fig, ax = plt.subplots(figsize=(6, 6))
    for city, grp in test.groupby("city"):
        ax.scatter(grp["pm25"], grp["q50"], alpha=0.4, label=city, s=15)
    lim = [0, test[["pm25", "q50"]].max().max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Observed PM2.5 (µg/m³)")
    ax.set_ylabel("Predicted PM2.5 (µg/m³)")
    ax.set_title("PhysGNN q50 vs observed (test set)")
    ax.legend(title="City")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _time_series_with_interval(df: pd.DataFrame, path: Path) -> Path:
    test = _test_rows(df)
    # Pick the station with the most test rows.
    station_counts = test.groupby(["city", "station_name"]).size()
    (city, station), _ = station_counts.idxmax(), station_counts.max()
    sub = test[(test["city"] == city) & (test["station_name"] == station)].sort_values("date_ist")

    fig, ax = plt.subplots(figsize=(10, 4))
    dates = pd.to_datetime(sub["date_ist"])
    ax.plot(dates, sub["pm25"], label="Observed", color="black")
    ax.plot(dates, sub["q50"], label="Predicted q50", color="C0")
    ax.fill_between(dates, sub["q05"], sub["q95"], alpha=0.2, color="C0", label="90 % interval")
    ax.set_xlabel("Date")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"{station}, {city} — test-set time series")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _calibration_by_strata(df: pd.DataFrame, path: Path) -> Path:
    if "city_season" not in df.columns:
        df = df.copy()
        df["city_season"] = df["city"].astype(str) + " — " + df["season"].astype(str)
    picp = df.groupby("city_season").apply(lambda g: np.mean((g["pm25"] >= g["q05"]) & (g["pm25"] <= g["q95"])))
    picp = picp.reset_index(name="picp")

    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(picp)), 4))
    sns.barplot(data=picp, x="city_season", y="picp", ax=ax)
    ax.axhline(0.90, color="red", linestyle="--", label="target 90 %")
    ax.set_ylim(0, 1)
    ax.set_ylabel("PICP")
    ax.set_xlabel("City — Season")
    ax.set_title("Empirical coverage by city and season")
    ax.legend()
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-model, per-city summary of test-set metrics."""
    rows = []
    for (model, city), grp in df[df["split"] == "test"].groupby(["model", "city"]):
        m = _regression_metrics(grp)
        rows.append({"model": model, "city": city, **m})
    return pd.DataFrame(rows)
