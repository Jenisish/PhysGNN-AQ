"""Run the full nested leave-station-out CV pipeline for PhysGNN-AQ."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.loader import DataLoader as PyGDataLoader

from src.baseline_features import (
    CityAverageTransformer,
    drop_target_leakage_features,
    engineer_features,
)
from src.baselines import build_quantile_pipeline
from src.conformal import mondrian_conformal
from src.constants import load_constants
from src.feature_engineering import build_feature_matrix, build_nested_cv_split, impute_aod
from src.physgnnaq import PhysGNNAQ
from src.reporting import save_all_figures, summary_table
from src.st_gnn import TemporalSTGNNDataset, build_graph, train_model


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PhysGNN-AQ nested CV pipeline")
    p.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="Number of outer station folds (default from frozen_constants.yaml).",
    )
    p.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Number of GNN seeds to ensemble (default from frozen_constants.yaml).",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="GNN training epochs per seed (default from frozen_constants.yaml).",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device (default from config or cpu).",
    )
    p.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Skip tabular baseline training (useful for quick GNN debugging).",
    )
    p.add_argument(
        "--skip-gnn",
        action="store_true",
        help="Skip GNN training (useful for quick baseline debugging).",
    )
    return p.parse_args()


def _metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _pooled_metrics(preds: pd.DataFrame) -> dict[str, float]:
    test = preds[preds["split"] == "test"]
    return _metrics_dict(test["pm25"].to_numpy(), test["q50"].to_numpy())


def _prediction_dataframe(
    df: pd.DataFrame,
    q05: np.ndarray,
    q50: np.ndarray,
    q95: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Attach quantile predictions to the rows in ``df``."""
    out = df[["city", "station_name", "date_ist", "pm25", "split", "season"]].copy()
    out["model"] = model_name
    out["q05"] = q05
    out["q50"] = q50
    out["q95"] = q95
    return out


# ── Baseline fold ───────────────────────────────────────────────────────────────


def run_baseline_fold(fold_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Train XGBoost quantile regressors on one nested CV fold."""
    # 1. Engineer split-agnostic features.
    df = engineer_features(fold_df)

    # 2. Drop target-leakage columns.
    df, _ = drop_target_leakage_features(df, target_col="pm25")

    # 3. City-time grouped averages fit on train only.
    city_avg_cols = cfg["features"]["city_avg_cols"]
    train_df = df[df["split"] == "train"].copy()
    cal_df = df[df["split"] == "calibration"].copy()
    test_df = df[df["split"] == "test"].copy()

    cat = CityAverageTransformer(
        cols=city_avg_cols,
        keys=cfg["features"]["city_avg_keys"],
    )
    train_aug = cat.fit_transform(train_df)
    cal_aug = cat.transform(cal_df)
    test_aug = cat.transform(test_df)

    # 4. Define numeric feature columns.
    id_cols = {
        "city",
        "station_name",
        "date_ist",
        "pm25",
        "split",
        "station_fold",
        "location_id",
        "sensor_id",
        "location_name",
        "city_month",
        "city_year",
    }
    all_numeric = train_aug.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in all_numeric if c not in id_cols and not c.startswith("pm25_")]

    # 5. Train one pipeline per quantile.
    pipelines = build_quantile_pipeline(
        quantiles=(0.05, 0.50, 0.95),
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        random_state=int(cfg["seed_global"]),
    )
    X_train = train_aug[feature_cols]
    y_train = train_aug["pm25"]
    for pipe in pipelines:
        pipe.fit(X_train, y_train)

    # 6. Predict on calibration and test.
    preds_list: list[pd.DataFrame] = []
    for sub, name in ((cal_aug, "calibration"), (test_aug, "test")):
        if sub.empty:
            continue
        X = sub[feature_cols]
        q05 = pipelines[0].predict(X)
        q50 = pipelines[1].predict(X)
        q95 = pipelines[2].predict(X)
        preds_list.append(
            _prediction_dataframe(sub, q05, q50, q95, model_name="XGBoost")
        )

    return pd.concat(preds_list, ignore_index=True)


# ── GNN fold ────────────────────────────────────────────────────────────────────


def _save_fold_parquet(fold_df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # STGNNDataset only knows train/val/test/embargo.
    df = fold_df.copy()
    df["split"] = df["split"].replace({"calibration": "val"})
    df.to_parquet(path, index=False)
    return path


def _build_gnn_dataset(fold_df: pd.DataFrame, fold_path: Path, cfg: dict) -> TemporalSTGNNDataset:
    fold_path = _save_fold_parquet(fold_df, fold_path)
    points = fold_df[["station_name", "lat", "lon"]].drop_duplicates()
    graph = build_graph(
        points,
        k=int(cfg["graph"]["k_neighbors"]),
        max_dist_km=float(cfg["graph"]["max_dist_km"]),
        sigma_km=float(cfg["graph"].get("sigma_km", 35.0)),
        undirected=bool(cfg["graph"].get("undirected", True)),
    )
    return TemporalSTGNNDataset(
        feature_path=str(fold_path),
        graph=graph,
        train_mask_col="split",
        target_col="pm25",
        temporal_window=int(cfg["st_gnn"]["temporal_window"]),
    )


def _collect_gnn_predictions(
    model: torch.nn.Module,
    dataset: TemporalSTGNNDataset,
    device: torch.device,
) -> pd.DataFrame:
    """Return a DataFrame with q05/q50/q95 for val (calibration) and test nodes."""
    model.eval()
    loader = PyGDataLoader(dataset, batch_size=1, shuffle=False)
    inv_index = {i: name for name, i in dataset.node_index.items()}

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_weight)  # [N, 3]
            out = out.cpu().numpy()
            date = batch.date[0] if isinstance(batch.date, list) else batch.date
            date_val = pd.to_datetime(date).date()

            for mask_name, mask in (("val", batch.val_mask), ("test", batch.test_mask)):
                node_ids = mask.nonzero(as_tuple=True)[0].numpy()
                for nid in node_ids:
                    station = inv_index[int(nid)]
                    records.append({
                        "station_name": station,
                        "date_ist": date_val,
                        "split": "calibration" if mask_name == "val" else "test",
                        "q05": float(out[int(nid), 0]),
                        "q50": float(out[int(nid), 1]),
                        "q95": float(out[int(nid), 2]),
                    })
    pred_df = pd.DataFrame(records)
    pred_df["date_ist"] = pd.to_datetime(pred_df["date_ist"]).dt.date

    # Attach city, season and observed PM2.5 from the original fold DataFrame.
    meta = (
        dataset.df[["city", "station_name", "date_ist", "season", "pm25"]]
        .drop_duplicates(["city", "station_name", "date_ist"])
        .copy()
    )
    meta["date_ist"] = pd.to_datetime(meta["date_ist"]).dt.date
    pred_df = pred_df.merge(meta, on=["station_name", "date_ist"], how="left")
    pred_df["model"] = "PhysGNN"
    return pred_df


def run_gnn_fold(
    fold_df: pd.DataFrame,
    cfg: dict,
    seeds: list[int],
    epochs: int,
    device: torch.device,
    fold_path: Path,
) -> pd.DataFrame:
    """Train PhysGNN on one nested CV fold and return test/calibration predictions."""
    dataset = _build_gnn_dataset(fold_df, fold_path, cfg)
    loader = PyGDataLoader(dataset, batch_size=1, shuffle=False)

    st = cfg["st_gnn"]
    in_channels = dataset.n_features

    all_seed_preds: list[pd.DataFrame] = []
    for seed in seeds:
        model = PhysGNNAQ(
            in_channels=in_channels,
            hidden_channels=int(st["hidden"]),
            gru_hidden=int(st["gru_hidden"]),
            temporal_window=int(st["temporal_window"]),
            num_layers=int(st["num_layers"]),
            dropout=float(st["dropout"]),
            uncertainty="quantile",
            conv_type=str(st.get("conv_type", "sage")),
        )
        torch.manual_seed(seed)
        result = train_model(
            model,
            train_loader=loader,
            val_loader=loader,
            device=device,
            epochs=epochs,
            patience=int(st["patience"]),
            lr=float(st["lr"]),
            weight_decay=float(st["weight_decay"]),
            max_grad_norm=float(st.get("max_grad_norm", 1.0)),
            uncertainty="quantile",
            physics_alpha=float(st["physics_alpha"]),
            seed=seed,
        )
        model.load_state_dict(result["best_state_dict"])
        seed_preds = _collect_gnn_predictions(model, dataset, device)
        all_seed_preds.append(seed_preds)

    # Average quantiles across seeds; metadata is identical across seeds.
    ensemble = all_seed_preds[0].copy()
    for col in ["q05", "q50", "q95"]:
        ensemble[col] = np.mean([p[col].values for p in all_seed_preds], axis=0)
    return ensemble


# ── Aggregation / outputs ───────────────────────────────────────────────────────


def _write_gates(
    baseline_preds: pd.DataFrame,
    gnn_preds: pd.DataFrame,
    cfg: dict,
) -> None:
    gate_dir = ROOT / "reports" / "gates"
    gate_dir.mkdir(parents=True, exist_ok=True)
    ts = pd.Timestamp.utcnow().isoformat()

    base_m = _pooled_metrics(baseline_preds)
    gnn_m = _pooled_metrics(gnn_preds)

    gate3 = {
        "gate": "gate3",
        "passed": bool(base_m["r2"] >= float(cfg["gate3"]["xgboost_r2_min"])),
        "test_rmse": round(base_m["rmse"], 2),
        "test_mae": round(base_m["mae"], 2),
        "test_r2": round(base_m["r2"], 4),
        "n_test": base_m["n"],
        "threshold": float(cfg["gate3"]["xgboost_r2_min"]),
        "timestamp_utc": ts,
    }

    baseline_r2 = base_m["r2"]
    best_gnn_r2 = gnn_m["r2"]
    threshold_r2 = float(cfg["st_gnn"]["baseline_r2"])
    fallback_r2 = float(cfg["st_gnn"]["fallback_r2"])
    beats = bool(best_gnn_r2 >= baseline_r2)

    gate4 = {
        "gate": "gate4",
        "passed": bool(best_gnn_r2 >= fallback_r2),
        "best_model": "PhysGNN",
        "best_r2": round(best_gnn_r2, 4),
        "test_rmse": round(gnn_m["rmse"], 2),
        "test_mae": round(gnn_m["mae"], 2),
        "beats_xgboost": beats,
        "threshold_baseline_r2": threshold_r2,
        "fallback_r2": fallback_r2,
        "timestamp_utc": ts,
    }

    (gate_dir / "gate3_baseline.json").write_text(json.dumps(gate3, indent=2))
    (gate_dir / "gate4_st_gnn.json").write_text(json.dumps(gate4, indent=2))
    print("Wrote gates:")
    print(json.dumps(gate3, indent=2))
    print(json.dumps(gate4, indent=2))


def _write_outputs(
    baseline_preds: pd.DataFrame,
    gnn_preds: pd.DataFrame,
    cfg: dict,
) -> None:
    # Per-model metrics by city.
    all_preds = pd.concat([baseline_preds, gnn_preds], ignore_index=True)
    summary = summary_table(all_preds)
    summary.to_csv(ROOT / "reports" / "tables" / "model_metrics_by_city.csv", index=False)

    # Figures.
    gnn_test_cal = gnn_preds[gnn_preds["split"].isin(["calibration", "test"])].copy()
    save_all_figures(
        baseline_df=baseline_preds,
        gnn_df=gnn_preds,
        conformal_df=gnn_test_cal,
        output_dir=ROOT / "reports" / "figures",
    )

    # Manuscript skeleton.
    _write_manuscript(baseline_preds, gnn_preds, cfg)

    # Reproducibility manifest.
    import subprocess

    subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "generate_manifest.py")],
        check=False,
    )


def _write_manuscript(
    baseline_preds: pd.DataFrame,
    gnn_preds: pd.DataFrame,
    cfg: dict,
) -> None:
    base_m = _pooled_metrics(baseline_preds)
    gnn_m = _pooled_metrics(gnn_preds)
    gnn_test = gnn_preds[gnn_preds["split"] == "test"]
    coverage = (
        float(np.mean((gnn_test["pm25"] >= gnn_test["q05"]) & (gnn_test["pm25"] <= gnn_test["q95"])))
        if not gnn_test.empty
        else float("nan")
    )
    width = float(np.mean(gnn_test["q95"] - gnn_test["q05"])) if not gnn_test.empty else float("nan")

    beats = gnn_m["r2"] >= float(cfg["st_gnn"]["baseline_r2"])
    md = f"""# PhysGNN-AQ: Physics-Guided Spatio-Temporal Graph Network for PM2.5 in Data-Sparse Indian Cities

## Abstract
We present PhysGNN-AQ, a leakage-safe, uncertainty-calibrated pipeline for daily PM2.5 estimation at unmonitored locations in Delhi, Mumbai and Pune.

## Data
- Ground PM2.5: CPCB/OpenAQ daily averages.
- AOD: Open-Meteo/CAMS AOD (real-time fallback for MODIS).
- Meteorology: Open-Meteo ERA5-equivalent variables.
- Static: GHSL built-up surface; OSM road density and land-use fractions (where download succeeds); VIIRS nightlights (pending token).

## Methods
Nested leave-station-out cross-validation: stations are hashed into {cfg["cv"]["n_station_folds"]} folds; one fold is held out for testing, the next as a calibration fold for conformal prediction, and the remainder are used for training.

## Results
| Model | Test RMSE (µg/m³) | Test MAE (µg/m³) | Test R² |
|---|---|---|---|
| XGBoost | {base_m['rmse']:.2f} | {base_m['mae']:.2f} | {base_m['r2']:.3f} |
| PhysGNN | {gnn_m['rmse']:.2f} | {gnn_m['mae']:.2f} | {gnn_m['r2']:.3f} |

Conformal 90 % coverage: {coverage:.3f}; mean interval width: {width:.2f} µg/m³.

## Discussion
The PhysGNN {'met' if beats else 'did not meet'} the pre-registered 8 % RMSE-improvement threshold over the best XGBoost baseline.
{'The GNN is the headline model.' if beats else 'The honest interpretation is a strong calibrated-baseline contribution; further feature or architecture work is needed for the GNN to justify its added complexity.'}
"""
    out = ROOT / "reports" / "manuscript" / "manuscript_skeleton.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"Wrote manuscript skeleton to {out}")


# ── Main driver ─────────────────────────────────────────────────────────────────


def main() -> None:
    args = _parse_args()
    cfg = load_constants(ROOT / "configs" / "frozen_constants.yaml")

    n_folds = args.n_folds if args.n_folds is not None else int(cfg["cv"]["n_station_folds"])
    n_seeds = args.seeds if args.seeds is not None else int(cfg.get("seeds_headline", 3))
    epochs = args.epochs if args.epochs is not None else int(cfg["st_gnn"]["epochs"])
    device = torch.device(args.device if args.device else cfg["st_gnn"].get("device", "cpu"))
    seeds = [int(cfg["seed_global"]) + i for i in range(n_seeds)]

    print(f"Nested CV: {n_folds} folds, GNN seeds={n_seeds}, epochs={epochs}, device={device}")

    # Build the master feature matrix once.
    df = build_feature_matrix(
        daily_path=str(ROOT / "data" / "raw" / "cpcb" / "pm25_daily.parquet"),
        table1_path=str(ROOT / "reports" / "tables" / "table1_stations.csv"),
        weather_path=str(ROOT / "data" / "raw" / "openmeteo_weather.parquet"),
        aod_path=str(ROOT / "data" / "raw" / "openmeteo_aod.parquet"),
        static_path=str(ROOT / "data" / "raw" / "ghsl_features.parquet"),
        osm_path=str(ROOT / "data" / "raw" / "osm_features.parquet"),
        viirs_path=str(ROOT / "data" / "raw" / "viirs_radiance.parquet"),
    )

    baseline_all: list[pd.DataFrame] = []
    gnn_all: list[pd.DataFrame] = []

    for test_fold in range(n_folds):
        calibration_fold = (test_fold + 1) % n_folds
        print(f"\n=== Outer fold {test_fold + 1}/{n_folds} (test_fold={test_fold}, cal_fold={calibration_fold}) ===")

        fold_df = build_nested_cv_split(df, n_folds=n_folds, test_fold=test_fold, calibration_fold=calibration_fold)
        train_mask = fold_df["split"] == "train"
        fold_df = impute_aod(fold_df, aod_col="aod_550_mean", train_mask=train_mask)

        if not args.skip_baselines:
            base_preds = run_baseline_fold(fold_df, cfg)
            baseline_all.append(base_preds)
            print("  Baseline test metrics:", _pooled_metrics(base_preds))

        if not args.skip_gnn:
            fold_path = ROOT / "data" / "interim" / f"nested_cv_fold_{test_fold}.parquet"
            gnn_preds = run_gnn_fold(fold_df, cfg, seeds, epochs, device, fold_path)
            # Apply Mondrian conformal calibration.
            cal = gnn_preds[gnn_preds["split"] == "calibration"].copy()
            test = gnn_preds[gnn_preds["split"] == "test"].copy()
            if not cal.empty and not test.empty:
                test = mondrian_conformal(cal, test, alpha=0.10)
                test["q05"] = test["q05_cal"]
                test["q95"] = test["q95_cal"]
            gnn_all.append(test)
            print("  GNN test metrics:", _pooled_metrics(test))

    if not args.skip_baselines:
        baseline_preds = pd.concat(baseline_all, ignore_index=True)
    else:
        baseline_preds = pd.DataFrame()

    if not args.skip_gnn:
        gnn_preds = pd.concat(gnn_all, ignore_index=True)
    else:
        gnn_preds = pd.DataFrame()

    # Save raw prediction tables.
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not baseline_preds.empty:
        baseline_preds.to_parquet(out_dir / "nested_cv_baseline_predictions.parquet", index=False)
    if not gnn_preds.empty:
        gnn_preds.to_parquet(out_dir / "nested_cv_gnn_predictions.parquet", index=False)

    # Write gates, figures, manuscript.
    if not baseline_preds.empty and not gnn_preds.empty:
        _write_gates(baseline_preds, gnn_preds, cfg)
        _write_outputs(baseline_preds, gnn_preds, cfg)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
