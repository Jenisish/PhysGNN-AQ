from __future__ import annotations

import numpy as np
import pandas as pd

from src.reporting import save_all_figures, summary_table


def _make_df(model: str, n: int = 100) -> pd.DataFrame:
    np.random.seed(0)
    y = np.random.gamma(2, 30, size=n)
    return pd.DataFrame({
        "city": np.random.choice(["Delhi", "Mumbai"], size=n),
        "station_name": np.random.choice(["S1", "S2"], size=n),
        "date_ist": pd.date_range("2024-01-01", periods=n).date,
        "pm25": y,
        "q50": y + np.random.normal(0, 8, size=n),
        "q05": y - 15,
        "q95": y + 15,
        "split": "test",
        "model": model,
        "season": np.random.choice(["Winter", "Summer"], size=n),
    })


def test_summary_table_computes_metrics(tmp_path):
    df = _make_df("PhysGNN")
    table = summary_table(df)
    assert set(table.columns) >= {"model", "city", "rmse", "mae", "r2"}
    assert not table["r2"].isna().any()


def test_save_all_figures_creates_pngs(tmp_path):
    baseline = _make_df("XGBoost")
    gnn = _make_df("PhysGNN")
    paths = save_all_figures(baseline, gnn, output_dir=tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.exists()
        assert p.suffix == ".png"
