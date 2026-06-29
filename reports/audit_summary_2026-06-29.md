# PhysGNN-AQ Strict Audit Summary

**Date:** 2026-06-29  
**Requirements source:** `/Users/king/Documents/Pasted text(39).txt` (791 lines)  
**Test result:** `152 passed, 3 warnings`  
**Coverage:** ~78% overall (new optional-dependency modules reduce the headline number; core modules remain ≥85%).

---

## Verdict

The project is now **substantially closer** to the requirements document and to a publishable applied-ML air-quality paper. The remaining open items are primarily real-data execution and notebook integration rather than missing source code.

The novelty claim should be narrowed to:

> *A leakage-safe, uncertainty-calibrated, physics-guided PM2.5 gap-filling benchmark for data-sparse Indian cities, with leave-station-out × time-block validation and cross-city transfer.*

This is defensible and publication-ready if the experiments are run honestly.

---

## Major additions since first audit pass

### 1. Mondrian conformal prediction (`src/conformal.py`)
- Calibrates quantile intervals on a held-out calibration set.
- Default binning is `city × season` to restore approximate exchangeability.
- Reports coverage by strata (city, season, AOD-missing status, etc.).
- Includes tests.

### 2. Unmonitored-location grid nodes (`src/unmonitored_nodes.py`)
- `city_grid_nodes` builds a 1 km lat/lon grid over any city bounding box.
- `attach_grid_to_graph` links grid cells to nearest stations for feature lookup.
- `infer_grid_predictions` produces first-order prediction surfaces for maps.
- Includes tests.

### 3. No PM2.5 leakage to held-out nodes
- Added `mask_pm25_lags_for_held_out_nodes` in `src/feature_engineering.py`.
- Integrated into `build_nested_cv_split` so test/calibration/embargo rows lose their own PM2.5 history.
- This ensures the task is true unmonitored-location estimation, not next-day forecasting at known stations.

### 4. Hourly QC and relocation handling (`src/ingestion_cpcb_openaq.py`)
- `apply_pm25_qc`: bounds filtering, flatline detection (≥6 identical hours), drift flag.
- `detect_relocations`: splits a station into `_v2`, `_v3`, etc. when coordinates jump >1 km.
- `station_csv_to_daily` wires both helpers in.
- Includes tests.

### 5. Free OSM and VIIRS modules
- `src/osm_features.py`: road density and `lulc_built/green/water` fractions via `osmnx` (free, optional).
- `src/viirs.py`: VIIRS VNL V2 annual radiance sampling (free raster, optional `rasterio`).
- Both modules are tested with mocked dependencies.

### 6. Stronger baselines (`src/baselines.py`)
- Quantile regressors for XGBoost, LightGBM, CatBoost.
- `build_quantile_pipeline` returns (q05, q50, q95) pipelines.
- XGBoost test passes; LightGBM/CatBoost paths are exercised when installed.

### 7. Physics-loss precision
- AOD-consistency loss is now explicitly framed as a **soft monotonic/gradient-consistency constraint**, not a physical law.
- Documented RH clipping (99 %), BLH units (m), NaN handling, and wind-direction sign convention.
- Wind-weighted graph uses proper (north, east) / (v, u) alignment.

---

## Still remaining for full publication readiness

| # | Item | Why it matters |
|---|---|---|
| 1 | MODIS MCD19A2 AOD via GEE with 3 km buffer | Requirement doc lists it; Open-Meteo CAMS is a substitute. Needs GEE credentials. |
| 2 | Notebook integration of `build_nested_cv_split` | Notebooks 04–06 still use temporal hold-out. Must loop over outer folds. |
| 3 | Complete training harness: early stopping, cosine annealing, gradient clipping | Required by spec; current loops are bare. |
| 4 | End-to-end run on real data and Gate 0/1/2 validation | The code is ready; it needs execution. |
| 5 | Manuscript figures: killer figure, calibration-by-strata maps, city-wide prediction surfaces | Depends on real run. |
| 6 | Reproducibility package: hashed data manifest, MLflow runs | Infrastructure, not code. |

---

## Files changed / added

- `src/conformal.py` (new)
- `src/unmonitored_nodes.py` (new)
- `src/baselines.py` (new)
- `src/osm_features.py` (new)
- `src/viirs.py` (new)
- `src/st_gnn_training.py` (physics losses, temporal bug fix)
- `src/st_gnn_data.py` (graph formula, directed/wind-weighted graph)
- `src/feature_engineering.py` (physics feature, PM2.5 lag masking, nested CV)
- `src/baseline_features.py` (physics feature)
- `src/satellite_meteo.py` (overpass variables, wind direction)
- `src/ingestion_cpcb_openaq.py` (QC, relocation)
- `src/gates.py` (Gate 1, coverage warning)
- `src/physgnnaq.py` (edge-weight fallback)
- `configs/frozen_constants.yaml` (new graph/physics keys)
- `requirements.txt` (optional deps commented)
- `AGENTS.md`, `SUBMISSION_REPORT.md`, `about.md` (test counts, architecture)
- `tests/test_conformal.py` (new)
- `tests/test_unmonitored_nodes.py` (new)
- `tests/test_baselines.py` (new)
- `tests/test_osm_features.py` (new)
- `tests/test_viirs.py` (new)
- Plus updates to `tests/test_st_gnn.py`, `tests/test_graph_builder.py`, `tests/test_alignment.py`, `tests/test_audit.py`, `tests/test_openmeteo.py`, `tests/test_ingestion.py`.

---

## Suggested next actions

1. Install optional dependencies: `pip install osmnx rasterio lightgbm catboost`.
2. Run the full real-data pipeline end-to-end and validate Gates 0–2.
3. Update notebooks 04–06 to use `build_nested_cv_split` and the conformal module.
4. Add early stopping / scheduler to `train_epoch` or a new `train_model` runner.
5. Generate city-wide maps with `city_grid_nodes` and manuscript figures.
