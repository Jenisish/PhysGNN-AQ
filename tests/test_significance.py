"""Tests for statistical significance testing module."""

from __future__ import annotations

import numpy as np

from src.significance import block_bootstrap_ci, morans_i, nadeau_bengio_test


# ── Nadeau-Bengio tests ────────────────────────────────────────────────────────


def test_nadeau_bengio_identical_errors_not_significant():
    """Identical per-fold errors → not significant (p ≈ 1)."""
    errors = np.array([10.0, 12.0, 11.0, 13.0, 9.0])
    result = nadeau_bengio_test(errors, errors, n_train=800, n_test=200, n_folds=5)
    assert result["p_value"] > 0.5
    assert result["significant_005"] is False


def test_nadeau_bengio_clearly_different_errors_significant():
    """Clearly different errors → significant (p < 0.05)."""
    # Large gap with small (but non-zero) variance so the corrected test rejects.
    model_errors = np.array([5.0, 5.2, 4.9, 5.1, 5.0])
    baseline_errors = np.array([50.0, 50.3, 49.8, 50.2, 50.1])
    result = nadeau_bengio_test(
        model_errors, baseline_errors, n_train=8000, n_test=200, n_folds=5
    )
    assert result["p_value"] < 0.05
    assert result["significant_005"] is True


def test_nadeau_bengio_more_conservative_than_naive():
    """Corrected p-value should be ≥ naive paired t-test p-value."""
    from scipy import stats

    model_errors = np.array([8.0, 9.0, 7.5, 10.0, 8.5])
    baseline_errors = np.array([10.0, 11.0, 9.5, 12.0, 10.5])

    # Naive paired t-test.
    _, naive_p = stats.ttest_rel(model_errors, baseline_errors)

    # Corrected test.
    result = nadeau_bengio_test(
        model_errors, baseline_errors, n_train=800, n_test=200, n_folds=5
    )
    # The corrected test inflates variance → larger p (more conservative).
    assert result["p_value"] >= naive_p - 1e-10


# ── Block bootstrap tests ─────────────────────────────────────────────────────


def test_block_bootstrap_returns_ci_bounds():
    rng = np.random.default_rng(42)
    n = 100
    errors = rng.normal(10, 2, n)
    stations = np.repeat(["S1", "S2", "S3", "S4", "S5"], 20)
    blocks = np.tile(np.arange(20), 5)

    result = block_bootstrap_ci(errors, stations, blocks, n_bootstrap=200, seed=42)
    assert "mean" in result
    assert "ci_lower" in result
    assert "ci_upper" in result
    assert "se" in result
    assert result["ci_lower"] <= result["mean"] <= result["ci_upper"]


def test_block_bootstrap_ci_narrows_with_more_data():
    """CI width should decrease with more data (or be smaller variability)."""
    rng = np.random.default_rng(0)
    errors = rng.normal(10, 0.1, 200)  # Very tight distribution
    stations = np.repeat([f"S{i}" for i in range(10)], 20)
    blocks = np.tile(np.arange(20), 10)

    result = block_bootstrap_ci(errors, stations, blocks, n_bootstrap=500, seed=0)
    ci_width = result["ci_upper"] - result["ci_lower"]
    # Tight data → narrow CI
    assert ci_width < 2.0


# ── Moran's I tests ────────────────────────────────────────────────────────────


def test_morans_i_random_residuals_near_zero():
    """Random residuals should produce Moran's I near the expected value."""
    rng = np.random.default_rng(42)
    n = 30
    residuals = rng.normal(0, 1, n)
    coords = np.column_stack([rng.uniform(18, 29, n), rng.uniform(72, 78, n)])

    result = morans_i(residuals, coords, k=5)
    # For random data, I should be near expected_I = -1/(n-1)
    assert abs(result["I"] - result["expected_I"]) < 1.0
    # p-value should not be extreme
    assert result["p_value"] > 0.01


def test_morans_i_spatially_clustered_residuals_positive():
    """Spatially clustered residuals should produce positive Moran's I."""
    # Create clustered residuals: north = positive, south = negative.
    n = 20
    lats = np.concatenate([np.full(10, 28.0), np.full(10, 19.0)])
    lons = np.full(n, 77.0)
    coords = np.column_stack([lats, lons])
    residuals = np.concatenate([np.full(10, 5.0), np.full(10, -5.0)])

    result = morans_i(residuals, coords, k=5)
    assert result["I"] > 0  # Positive spatial autocorrelation
