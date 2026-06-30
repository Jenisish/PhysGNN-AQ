from __future__ import annotations

import numpy as np

from src.utils import haversine_matrix

"""Statistical significance testing for cross-validated model comparisons.

Provides:
- Nadeau-Bengio corrected paired t-test (avoids the inflated Type-I error
  of naive paired t-tests on CV fold results).
- Station×time-block bootstrap confidence intervals.
- Moran's I for spatial autocorrelation of residuals.
"""




def nadeau_bengio_test(
    errors_model: np.ndarray,
    errors_baseline: np.ndarray,
    n_train: int,
    n_test: int,
    n_folds: int,
) -> dict[str, float]:
    """Nadeau-Bengio corrected paired t-test for cross-validated results.

    The naive paired t-test on CV fold results underestimates variance
    because folds share training data. The Nadeau-Bengio (2003) correction
    inflates the variance estimate by ``(1/n_folds + n_test/n_train)``.

    Parameters
    ----------
    errors_model:
        Per-fold errors (e.g., RMSE) for the model.
    errors_baseline:
        Per-fold errors for the baseline (same length as ``errors_model``).
    n_train:
        Average number of training samples per fold.
    n_test:
        Average number of test samples per fold.
    n_folds:
        Number of CV folds.

    Returns
    -------
    dict with ``t_stat``, ``p_value``, ``significant_005``.
    """
    from scipy import stats  # type: ignore[import-not-found]

    diff = np.asarray(errors_model) - np.asarray(errors_baseline)
    n = len(diff)
    mean_diff = np.mean(diff)
    var_diff = np.var(diff, ddof=1)

    # Nadeau-Bengio variance correction.
    correction = (1.0 / n_folds) + (n_test / max(n_train, 1))
    corrected_var = correction * var_diff

    if corrected_var < 1e-15 or n < 2:
        return {"t_stat": 0.0, "p_value": 1.0, "significant_005": False}

    t_stat = mean_diff / np.sqrt(corrected_var / n)
    p_value = float(2 * stats.t.sf(abs(t_stat), df=n - 1))

    return {
        "t_stat": float(t_stat),
        "p_value": p_value,
        "significant_005": p_value < 0.05,
    }


def block_bootstrap_ci(
    errors: np.ndarray,
    station_ids: np.ndarray,
    time_blocks: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    metric_fn: callable | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Station×time-block bootstrap confidence interval.

    Resamples (station, time_block) pairs with replacement to estimate
    the sampling distribution of a metric. Respects both spatial and
    temporal autocorrelation structure.

    Parameters
    ----------
    errors:
        Per-observation errors (e.g., absolute errors).
    station_ids:
        Station identifier per observation (same length as ``errors``).
    time_blocks:
        Time-block identifier per observation (same length as ``errors``).
    n_bootstrap:
        Number of bootstrap iterations.
    ci:
        Confidence level (0–1).
    metric_fn:
        Function ``f(errors_subset) -> float``. Defaults to RMSE.
    seed:
        Random seed.

    Returns
    -------
    dict with ``mean``, ``ci_lower``, ``ci_upper``, ``se``.
    """
    if metric_fn is None:
        def metric_fn(e):
            return float(np.sqrt(np.mean(e ** 2)))

    rng = np.random.default_rng(seed)
    errors = np.asarray(errors)
    station_ids = np.asarray(station_ids)
    time_blocks = np.asarray(time_blocks)

    # Build unique (station, time_block) pairs.
    pair_tuples = list(set(zip(station_ids.tolist(), time_blocks.tolist())))
    n_pairs = len(pair_tuples)

    boot_metrics: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        sampled_mask = np.zeros(len(errors), dtype=bool)
        for j in idx:
            s, t = pair_tuples[j]
            sampled_mask |= (station_ids == s) & (time_blocks == t)
        if sampled_mask.sum() > 0:
            boot_metrics.append(metric_fn(errors[sampled_mask]))

    if len(boot_metrics) == 0:
        return {"mean": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "se": np.nan}

    boot_arr = np.array(boot_metrics)
    alpha = 1 - ci
    return {
        "mean": float(np.mean(boot_arr)),
        "ci_lower": float(np.percentile(boot_arr, 100 * alpha / 2)),
        "ci_upper": float(np.percentile(boot_arr, 100 * (1 - alpha / 2))),
        "se": float(np.std(boot_arr)),
    }


def morans_i(
    residuals: np.ndarray,
    coords: np.ndarray,
    k: int = 5,
) -> dict[str, float]:
    """Moran's I statistic for spatial autocorrelation of residuals.

    Uses k-nearest-neighbor spatial weights from haversine distances.
    Near-zero I means the model captured spatial structure; positive I
    means residuals are spatially clustered (structure remains).

    Parameters
    ----------
    residuals:
        Model residuals ``[N]``.
    coords:
        Station coordinates ``[N, 2]`` as ``[lat, lon]`` in degrees.
    k:
        Number of nearest neighbours for the spatial weight matrix.

    Returns
    -------
    dict with ``I``, ``expected_I``, ``z_score``, ``p_value``.
    """
    residuals = np.asarray(residuals)
    coords = np.asarray(coords)
    n = len(residuals)
    if n < 3:
        return {"I": np.nan, "expected_I": np.nan, "z_score": np.nan, "p_value": np.nan}

    # Build kNN weight matrix from haversine distances.
    dist_matrix = haversine_matrix(coords)
    W = np.zeros((n, n))
    for i in range(n):
        dists_i = dist_matrix[i].copy()
        dists_i[i] = np.inf  # exclude self
        k_actual = min(k, n - 1)
        neighbors = np.argpartition(dists_i, k_actual)[:k_actual]
        W[i, neighbors] = 1.0

    # Row-standardize.
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    W = W / row_sums

    # Moran's I.
    z = residuals - residuals.mean()
    numerator = float(np.sum(W * np.outer(z, z)))
    denominator = float(np.sum(z ** 2))
    S0 = float(W.sum())

    if denominator < 1e-15 or S0 < 1e-15:
        return {"I": np.nan, "expected_I": np.nan, "z_score": np.nan, "p_value": np.nan}

    moran_i = (n / S0) * (numerator / denominator)
    expected_I = -1.0 / (n - 1)

    # Variance under normality assumption (simplified).
    S1 = float(np.sum((W + W.T) ** 2)) / 2.0
    S2 = float(np.sum((W.sum(axis=0) + W.sum(axis=1)) ** 2))
    k2 = float(np.sum(z ** 4) / n) / (float(np.sum(z ** 2) / n) ** 2)

    A = n * ((n ** 2 - 3 * n + 3) * S1 - n * S2 + 3 * S0 ** 2)
    B = k2 * ((n ** 2 - n) * S1 - 2 * n * S2 + 6 * S0 ** 2)
    C = (n - 1) * (n - 2) * (n - 3) * S0 ** 2

    if C < 1e-15:
        return {"I": moran_i, "expected_I": expected_I, "z_score": np.nan, "p_value": np.nan}

    var_I = (A - B) / C - expected_I ** 2
    if var_I <= 0:
        return {"I": moran_i, "expected_I": expected_I, "z_score": np.nan, "p_value": np.nan}

    z_score = (moran_i - expected_I) / np.sqrt(var_I)

    from scipy import stats  # type: ignore[import-not-found]
    p_value = float(2 * stats.norm.sf(abs(z_score)))

    return {
        "I": float(moran_i),
        "expected_I": float(expected_I),
        "z_score": float(z_score),
        "p_value": p_value,
    }
