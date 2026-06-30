"""Tests for tabular baseline wrappers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.baselines import (
    CNNLSTM,
    CatBoostQuantileRegressor,
    IDWRegressor,
    LightGBMQuantileRegressor,
    OrdinaryKrigingRegressor,
    RFQuantileRegressor,
    XGBoostQuantileRegressor,
    build_quantile_pipeline,
    build_vanilla_stgnn,
)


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
        quantiles=(0.05, 0.50, 0.95),
        n_estimators=10,
        n_jobs=1,
    )
    assert len(pipelines) == 3
    assert all("reg" in p.named_steps for p in pipelines)


# ── IDW baseline ────────────────────────────────────────────────────────────────


def test_idw_regressor_uses_spatial_weights():
    """IDW should weight nearby points more than distant ones."""
    coords_train = np.array([[28.6, 77.2], [28.7, 77.3], [19.1, 72.9]])
    y_train = np.array([100.0, 120.0, 50.0])
    X_train = pd.DataFrame({"lat": coords_train[:, 0], "lon": coords_train[:, 1]})

    # Test point near Delhi (28.65, 77.25) — should get ~110, not 50
    coords_test = np.array([[28.65, 77.25]])
    X_test = pd.DataFrame({"lat": coords_test[:, 0], "lon": coords_test[:, 1]})

    model = IDWRegressor(k=3, power=2.0)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    assert len(preds) == 1
    # Closer to Delhi stations (100, 120) than Mumbai (50)
    assert preds[0] > 80


# ── Kriging baseline ───────────────────────────────────────────────────────────


def test_kriging_regressor_returns_predictions():
    """Kriging should produce numeric predictions."""
    coords_train = np.array([[28.6, 77.2], [28.7, 77.3], [28.5, 77.1], [28.8, 77.4]])
    y_train = np.array([100.0, 120.0, 90.0, 130.0])
    X_train = pd.DataFrame({"lat": coords_train[:, 0], "lon": coords_train[:, 1]})

    coords_test = np.array([[28.65, 77.25]])
    X_test = pd.DataFrame({"lat": coords_test[:, 0], "lon": coords_test[:, 1]})

    model = OrdinaryKrigingRegressor(range_km=50.0, sill=1.0, nugget=0.1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    assert len(preds) == 1
    assert np.isfinite(preds[0])


# ── RF quantile baseline ───────────────────────────────────────────────────────


def test_rf_quantile_returns_predictions():
    """RF quantile should produce predictions from leaf distributions."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 4))
    y = X[:, 0] * 10 + rng.normal(scale=2, size=50) + 50

    model = RFQuantileRegressor(
        quantile=0.50, n_estimators=20, max_depth=5, random_state=42, n_jobs=1
    )
    model.fit(X, y)
    preds = model.predict(X[:5])

    assert len(preds) == 5
    assert all(np.isfinite(preds))


def test_rf_quantile_monotonicity():
    """q05 ≤ q50 ≤ q95 from the leaf distribution."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3))
    y = X[:, 0] * 5 + 50 + rng.normal(scale=5, size=80)

    models = {
        q: RFQuantileRegressor(quantile=q, n_estimators=30, random_state=42, n_jobs=1)
        for q in [0.05, 0.50, 0.95]
    }
    for m in models.values():
        m.fit(X, y)

    X_test = rng.normal(size=(10, 3))
    q05 = models[0.05].predict(X_test)
    q50 = models[0.50].predict(X_test)
    q95 = models[0.95].predict(X_test)

    # Monotonicity should generally hold (allow minor violations due to forest variance)
    assert np.mean(q05 <= q50 + 1e-6) >= 0.8
    assert np.mean(q50 <= q95 + 1e-6) >= 0.8


# ── LightGBM / CatBoost optional dep tests ────────────────────────────────────


def test_lightgbm_skips_when_not_installed():
    """LightGBM constructor works, but fit raises ImportError if not installed."""
    model = LightGBMQuantileRegressor(quantile=0.50)
    try:
        import lightgbm  # noqa: F401
        pytest.skip("lightgbm is installed; cannot test import error path")
    except ImportError:
        with pytest.raises(ImportError, match="lightgbm"):
            model.fit(np.zeros((10, 3)), np.zeros(10))


def test_catboost_skips_when_not_installed():
    """CatBoost constructor works, but fit raises ImportError if not installed."""
    model = CatBoostQuantileRegressor(quantile=0.50)
    try:
        import catboost  # noqa: F401
        pytest.skip("catboost is installed; cannot test import error path")
    except ImportError:
        with pytest.raises(ImportError, match="catboost"):
            model.fit(np.zeros((10, 3)), np.zeros(10))


# ── CNN-LSTM baseline ──────────────────────────────────────────────────────────


def test_cnn_lstm_output_shape():
    """CNN-LSTM output should be [N, n_quantiles]."""
    model = CNNLSTM(in_channels=4, hidden_channels=16, cnn_channels=8, lstm_hidden=16, n_quantiles=3)
    x = torch.randn(6, 7, 4)  # [N=6, T=7, F=4]
    out = model(x)
    assert out.shape == (6, 3)


def test_cnn_lstm_gradient_flows():
    """Verify gradients flow through the CNN-LSTM."""
    model = CNNLSTM(in_channels=4, cnn_channels=8, lstm_hidden=16, n_quantiles=1)
    x = torch.randn(4, 7, 4)
    out = model(x)
    loss = out.sum()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert p.grad.abs().sum() > 0


# ── Vanilla ST-GNN baseline ───────────────────────────────────────────────────


def test_vanilla_stgnn_is_physgnn_without_physics():
    """Vanilla ST-GNN should be a PhysGNNAQ with uncertainty='none'."""
    model = build_vanilla_stgnn(in_channels=4, hidden_channels=16, gru_hidden=16, num_layers=1)
    assert model.uncertainty == "none"

    # Forward pass should produce a single prediction per node (not quantiles)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_weight = torch.ones(3)
    x = torch.randn(3, 4)
    out = model(x, edge_index, edge_weight)
    assert out.shape == (3, 1)

