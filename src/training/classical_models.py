"""Classical ML Model Family (Ridge & Random Forest) with purged validation benchmarking."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.feature_store.hopsworks_repo import read_features_from_hopsworks
from src.processing.features import (
    TARGET_COL_MAP,
    TARGET_SOURCE_COLS,
    split_features_into_train_and_inference,
)
from src.training.eda_and_baseline import (
    EDA_OUTPUT_DIR,
    chronological_train_val_split,
    compute_regression_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODELS_OUTPUT_DIR = Path("artifacts/models")
CLASSICAL_MODELS_DIR = MODELS_OUTPUT_DIR / "classical"
METRICS_OUTPUT_FILE = MODELS_OUTPUT_DIR / "classical_metrics.json"
BASELINE_METRICS_FILE = EDA_OUTPUT_DIR / "baseline_metrics.json"

NON_FEATURE_COLS = {
    "record_id",
    "city",
    "timestamp_utc",
    "target_timestamp_utc",
    *TARGET_COL_MAP.values(),
}

# Physical domain bounds applied after .predict() so outputs stay realistic
PHYSICAL_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "target_aqi_24h": (0.0, 1000.0),
    "target_temp_c_24h": (-60.0, 60.0),
    "target_precip_mm_24h": (0.0, 500.0),
    "target_is_raining_24h": (0.0, 1.0),
    "target_humidity_pct_24h": (0.0, 100.0),
    "target_uv_index_24h": (0.0, 20.0),
    "target_wind_speed_ms_24h": (0.0, 120.0),
    "target_wind_deg_24h": (0.0, 360.0),
}


def get_feature_columns(training_df: pd.DataFrame) -> list[str]:
    """Return ordered numeric feature column names strictly excluding metadata and targets."""
    feature_cols = [c for c in training_df.columns if c not in NON_FEATURE_COLS]
    non_numeric = [
        c for c in feature_cols if not pd.api.types.is_numeric_dtype(training_df[c])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns detected: {non_numeric}")
    if int(training_df[feature_cols].isna().sum().sum()) > 0:
        raise ValueError("NaN values found in feature columns prior to model training.")
    return feature_cols


def clip_predictions(target_col: str, preds: np.ndarray) -> np.ndarray:
    """Clip raw model predictions to valid physical bounds for the target metric."""
    low, high = PHYSICAL_BOUNDS.get(target_col, (None, None))
    clipped = np.asarray(preds, dtype=float)
    if low is not None or high is not None:
        clipped = np.clip(clipped, a_min=low, a_max=high)
    return clipped


def _evaluate_with_domain_extras(
    target_col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute RMSE, MAE, safe R² plus circular angular MAE for wind direction."""
    metrics = compute_regression_metrics(y_true, y_pred)
    if target_col == "target_wind_deg_24h":
        raw_diff = np.abs(y_true - y_pred)
        circular_diff = np.minimum(raw_diff, 360.0 - raw_diff)
        metrics["circular_mae_deg"] = round(float(np.mean(circular_diff)), 4)
    return metrics


def _build_estimators() -> dict[str, Any]:
    """Instantiate fresh, un-fitted Ridge and Random Forest estimators for one target."""
    return {
        "ridge": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    }


def _load_baseline_metrics(baseline_path: Path = BASELINE_METRICS_FILE) -> dict[str, Any]:
    """Load Day 9 24-hour naive baseline metrics for direct apples-to-apples comparison."""
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Missing baseline file '{baseline_path}'. Run `python -m src.training.eda_and_baseline` first."
        )
    return json.loads(baseline_path.read_text(encoding="utf-8"))


def train_and_evaluate_classical_models(
    train_split: pd.DataFrame,
    val_split: pd.DataFrame,
    feature_cols: list[str],
    baseline_metrics: dict[str, dict[str, Any]],
    save_dir: Path = CLASSICAL_MODELS_DIR,
) -> dict[str, Any]:
    """Train Ridge & Random Forest for every target, persist .joblib weights, and compare vs naive."""
    X_train = train_split[feature_cols]
    X_val = val_split[feature_cols]

    metrics_by_target: dict[str, Any] = {}
    top_rf_importances: dict[str, dict[str, float]] = {}

    for source_col in TARGET_SOURCE_COLS:
        target_col = TARGET_COL_MAP[source_col]
        y_train = train_split[target_col].to_numpy(dtype=float)
        y_val = val_split[target_col].to_numpy(dtype=float)
        naive_rmse = float(baseline_metrics[target_col]["rmse"])

        target_results: dict[str, Any] = {
            "naive_24h": baseline_metrics[target_col],
        }

        estimators = _build_estimators()
        for model_name, estimator in estimators.items():
            # Fit strictly on training partition (scaler inside Pipeline never sees X_val)
            estimator.fit(X_train, y_train)
            raw_preds = estimator.predict(X_val)
            val_preds = clip_predictions(target_col, raw_preds)

            model_metrics = _evaluate_with_domain_extras(target_col, y_val, val_preds)
            target_results[model_name] = model_metrics

            model_dir = save_dir / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = model_dir / f"{target_col}.joblib"
            joblib.dump(estimator, artifact_path, compress=3)

            if model_name == "random_forest":
                importances = pd.Series(
                    estimator.feature_importances_,
                    index=feature_cols,
                ).sort_values(ascending=False)
                top_rf_importances[target_col] = {
                    k: round(float(v), 4) for k, v in importances.head(5).items()
                }

        # Select winning classical family per target by lowest validation RMSE
        best_model = min(
            ("ridge", "random_forest"),
            key=lambda m: target_results[m]["rmse"],
        )
        best_rmse = float(target_results[best_model]["rmse"])
        improvement_pct = (
            round((naive_rmse - best_rmse) / naive_rmse * 100.0, 2)
            if naive_rmse > 0.0
            else 0.0
        )

        target_results["best_classical_model"] = best_model
        target_results["best_classical_rmse"] = best_rmse
        target_results["rmse_improvement_vs_naive_pct"] = improvement_pct
        target_results["beats_naive_rmse"] = bool(best_rmse < naive_rmse)

        metrics_by_target[target_col] = target_results
        logger.info(
            "Target=%-25s | Naive=%.4f | Ridge=%.4f | RF=%.4f | Best=%s (%+.2f%%)",
            target_col,
            naive_rmse,
            target_results["ridge"]["rmse"],
            target_results["random_forest"]["rmse"],
            best_model,
            improvement_pct,
        )

    return {
        "metrics_by_target": metrics_by_target,
        "top_5_rf_importances": top_rf_importances,
    }


def run_classical_training_pipeline() -> dict[str, Any]:
    """Load features from Hopsworks, run purged split, train Ridge & RF, and save JSON summary."""
    cfg = load_config(require_db=False)
    baseline_payload = _load_baseline_metrics()

    features_df = read_features_from_hopsworks(cfg)
    training_df, _ = split_features_into_train_and_inference(features_df)
    train_split, val_split = chronological_train_val_split(training_df, train_fraction=0.8)
    feature_cols = get_feature_columns(training_df)

    logger.info(
        "Training Ridge & RandomForest on %d features | train=%d | val=%d",
        len(feature_cols),
        len(train_split),
        len(val_split),
    )

    results = train_and_evaluate_classical_models(
        train_split=train_split,
        val_split=val_split,
        feature_cols=feature_cols,
        baseline_metrics=baseline_payload["metrics"],
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_families": ["ridge", "random_forest"],
        "train_rows": int(len(train_split)),
        "val_rows": int(len(val_split)),
        "val_start_utc": val_split["timestamp_utc"].min().isoformat(),
        "val_end_utc": val_split["timestamp_utc"].max().isoformat(),
        "feature_cols": feature_cols,
        **results,
    }
    MODELS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_OUTPUT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved classical evaluation summary to %s", METRICS_OUTPUT_FILE.as_posix())
    return summary


if __name__ == "__main__":
    report = run_classical_training_pipeline()
    print("\n--- Classical ML Validation Leaderboard vs. 24h Naive Baseline ---")
    print(
        f"Features: {len(report['feature_cols'])} | Train: {report['train_rows']} | Val: {report['val_rows']}\n"
    )
    print(
        f"{'Target':<26} {'Naive':>8} {'Ridge':>8} {'RF':>8} {'Winner':<14} {'vs Naive':>9} {'Beats?':>7}"
    )
    print("-" * 88)
    for target, res in report["metrics_by_target"].items():
        beat_str = "YES" if res["beats_naive_rmse"] else "NO"
        print(
            f"{target:<26} "
            f"{res['naive_24h']['rmse']:>8.4f} "
            f"{res['ridge']['rmse']:>8.4f} "
            f"{res['random_forest']['rmse']:>8.4f} "
            f"{res['best_classical_model']:<14} "
            f"{res['rmse_improvement_vs_naive_pct']:>+8.2f}% "
            f"{beat_str:>7}"
        )

    print("\n--- Top 5 Random Forest Drivers (Temperature & AQI) ---")
    for key_target in ("target_temp_c_24h", "target_aqi_24h"):
        drivers = report["top_5_rf_importances"].get(key_target, {})
        print(f"  {key_target}: {drivers}")