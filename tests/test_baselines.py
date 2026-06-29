"""Tests for tabular baseline wrappers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.baselines import XGBoostQuantileRegressor, build_quantile_pipeline


def test_xgboost_quantile_regressor_fits_and_predicts():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 4)))
    y = X.sum(axis=1) + rng.normal(scale=0.1, size=100)
    model = XGBoostQuantileRegressor(
        quantile=0.50, n_estimators=50, max_depth=3, n_jobs=1, random_state=0
    )
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)


def test_build_quantile_pipeline_returns_three_pipelines():
    pipelines = build_quantile_pipeline(
        model_name="xgboost",
        quantiles=(0.05, 0.50, 0.95),
        n_estimators=10,
        n_jobs=1,
    )
    assert len(pipelines) == 3
    assert all("reg" in p.named_steps for p in pipelines)


def test_build_quantile_pipeline_rejects_unknown_model():
    with pytest.raises(ValueError):
        build_quantile_pipeline(model_name="notamodel")
