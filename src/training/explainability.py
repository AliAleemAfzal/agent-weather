"""Precomputed SHAP (TreeExplainer) global and local explanations for AgentWeather."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # Headless backend for Windows CLI and GitHub Actions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import load_config
from src.feature_store.hopsworks_repo import read_features_from_hopsworks
from src.processing.features import (
    TARGET_COL_MAP,
    TARGET_SOURCE_COLS,
    split_features_into_train_and_inference,
)
from src.training.classical_models import (
    CLASSICAL_MODELS_DIR,
    METRICS_OUTPUT_FILE as CLASSICAL_METRICS_FILE,
)
from src.training.eda_and_baseline import chronological_train_val_split
from src.training.registry_gate import MANIFEST_OUTPUT_FILE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TARGET_COLS = [TARGET_COL_MAP[col] for col in TARGET_SOURCE_COLS]

SHAP_OUTPUT_DIR = Path("artifacts/shap")
SHAP_SUMMARY_FILE = SHAP_OUTPUT_DIR / "shap_summary.json"
MAX_SHAP_SAMPLES = 200
TOP_GLOBAL_FEATURES = 10
TOP_LOCAL_FEATURES = 8

TARGET_LABELS = {
    "target_aqi_24h": "AQI (24h)",
    "target_temp_c_24h": "Temperature °C (24h)",
    "target_precip_mm_24h": "Precipitation mm (24h)",
    "target_is_raining_24h": "Rain Probability (24h)",
    "target_humidity_pct_24h": "Humidity % (24h)",
    "target_uv_index_24h": "UV Index (24h)",
    "target_wind_speed_ms_24h": "Wind Speed m/s (24h)",
    "target_wind_deg_24h": "Wind Direction ° (24h)",
}


def _compute_tree_shap(
    rf_model: Any,
    x_df: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Compute SHAP matrix (n_samples, n_features) and scalar base value safely across shap versions."""
    explainer = shap.TreeExplainer(rf_model)
    raw_sv = explainer.shap_values(x_df, check_additivity=False)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[0], dtype=float)
    else:
        sv = np.asarray(raw_sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    base_value = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])
    return sv, base_value


def _plot_global_importance_grid(
    global_top_by_target: dict[str, dict[str, float]],
    champion_map: dict[str, str],
    output_path: Path,
) -> None:
    """Render a 2x4 bar-chart grid showing top-10 mean |SHAP| drivers for all 8 targets."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(
        "AgentWeather SHAP — Global Mean |SHAP| Feature Importance (Random Forest TreeExplainer)",
        fontsize=14,
        fontweight="bold",
    )

    for ax, target_col in zip(axes.flat, TARGET_COLS):
        drivers = global_top_by_target[target_col]
        names = list(drivers.keys())[::-1]
        values = list(drivers.values())[::-1]

        champ = champion_map.get(target_col, "unknown")
        tag = "Champion" if champ == "random_forest" else f"RF surrogate (champ: {champ})"
        ax.barh(names, values, color="#2E86AB", alpha=0.9)
        ax.set_title(f"{TARGET_LABELS[target_col]}\n[{tag}]", fontsize=9.5)
        ax.set_xlabel("Mean |SHAP|", fontsize=8)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def _plot_beeswarm_pair(
    beeswarm_data: dict[str, dict[str, Any]],
    feature_cols: list[str],
    output_path: Path,
) -> None:
    """Render deterministic Matplotlib beeswarm plots for Temperature and AQI."""
    rng = np.random.default_rng(42)
    pair = [("target_temp_c_24h", "Temperature °C (24h)"), ("target_aqi_24h", "AQI US-EPA (24h)")]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    fig.suptitle(
        "AgentWeather SHAP — Directional Feature Impact (Validation Sample, n<=200)",
        fontsize=13,
        fontweight="bold",
    )

    last_scatter = None
    for ax, (target_col, title) in zip(axes, pair):
        entry = beeswarm_data[target_col]
        sv_matrix: np.ndarray = entry["shap_values"]
        x_sample: pd.DataFrame = entry["x_sample"]
        top_names = list(entry["top_10"].keys())[::-1]

        for y_pos, feat_name in enumerate(top_names):
            col_idx = feature_cols.index(feat_name)
            shap_col = sv_matrix[:, col_idx]
            feat_vals = x_sample[feat_name].to_numpy(dtype=float)

            f_min, f_max = float(feat_vals.min()), float(feat_vals.max())
            if f_max > f_min:
                norm_vals = (feat_vals - f_min) / (f_max - f_min)
            else:
                norm_vals = np.full_like(feat_vals, 0.5)

            jitter = rng.uniform(-0.22, 0.22, size=len(shap_col))
            last_scatter = ax.scatter(
                shap_col,
                np.full_like(shap_col, y_pos, dtype=float) + jitter,
                c=norm_vals,
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=14,
                alpha=0.78,
                edgecolors="none",
            )

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax.set_yticks(range(len(top_names)))
        ax.set_yticklabels(top_names, fontsize=8.5)
        ax.set_xlabel("SHAP Value (Impact on 24h Forecast)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 0.90, 0.93])
    if last_scatter is not None:
        cax = fig.add_axes([0.92, 0.16, 0.018, 0.68])
        cbar = fig.colorbar(last_scatter, cax=cax)
        cbar.set_label("Normalized Feature Value (Low = Blue, High = Red)", fontsize=9)

    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def run_shap_explainability(output_dir: Path = SHAP_OUTPUT_DIR) -> dict[str, Any]:
    """Compute global & local SHAP explanations across all 8 targets and persist dashboard artifacts."""
    if not CLASSICAL_METRICS_FILE.exists():
        raise FileNotFoundError(
            f"Missing '{CLASSICAL_METRICS_FILE.as_posix()}'. Run `python -m src.training.classical_models` first."
        )
    if not MANIFEST_OUTPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing '{MANIFEST_OUTPUT_FILE.as_posix()}'. Run `python -m src.training.registry_gate` first."
        )

    classical_meta = json.loads(CLASSICAL_METRICS_FILE.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_OUTPUT_FILE.read_text(encoding="utf-8"))
    feature_cols: list[str] = classical_meta["feature_cols"]
    champion_map = {t: info["winner_family"] for t, info in manifest["targets"].items()}

    cfg = load_config(require_db=False)
    features_df = read_features_from_hopsworks(cfg)
    training_df, _ = split_features_into_train_and_inference(features_df)
    _, val_split = chronological_train_val_split(training_df, train_fraction=0.8)

    sample_n = min(MAX_SHAP_SAMPLES, len(val_split))
    x_sample = val_split[feature_cols].sample(n=sample_n, random_state=42).reset_index(drop=True)
    latest_row_df = val_split.tail(1).reset_index(drop=True)
    latest_ts = pd.Timestamp(latest_row_df["timestamp_utc"].iloc[0]).isoformat()
    x_latest = latest_row_df[feature_cols]

    output_dir.mkdir(parents=True, exist_ok=True)
    global_top_by_target: dict[str, dict[str, float]] = {}
    beeswarm_data: dict[str, dict[str, Any]] = {}
    targets_report: dict[str, Any] = {}

    for target_col in TARGET_COLS:
        model_path = CLASSICAL_MODELS_DIR / "random_forest" / f"{target_col}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing Random Forest weights '{model_path.as_posix()}'. "
                "Run `python -m src.training.classical_models` first."
            )

        rf_model = joblib.load(model_path)
        sv_sample, _ = _compute_tree_shap(rf_model, x_sample)

        mean_abs = np.mean(np.abs(sv_sample), axis=0)
        ranked_idx = np.argsort(mean_abs)[::-1][:TOP_GLOBAL_FEATURES]
        top_10 = {feature_cols[i]: round(float(mean_abs[i]), 4) for i in ranked_idx}
        global_top_by_target[target_col] = top_10

        if target_col in ("target_temp_c_24h", "target_aqi_24h"):
            beeswarm_data[target_col] = {
                "shap_values": sv_sample,
                "x_sample": x_sample,
                "top_10": top_10,
            }

        sv_local_mat, local_base = _compute_tree_shap(rf_model, x_latest)
        sv_local = sv_local_mat[0]
        local_pred = float(rf_model.predict(x_latest)[0])
        local_order = np.argsort(np.abs(sv_local))[::-1][:TOP_LOCAL_FEATURES]
        local_contribs = [
            {
                "feature": feature_cols[i],
                "feature_value": round(float(x_latest.iloc[0, i]), 4),
                "shap_value": round(float(sv_local[i]), 4),
            }
            for i in local_order
        ]

        champ_family = champion_map.get(target_col, "unknown")
        is_direct = champ_family == "random_forest"
        note = (
            "Direct TreeExplainer explanation of the registered Random Forest champion."
            if is_direct
            else (
                f"Surrogate TreeExplainer explanation using Random Forest; "
                f"current registered champion is '{champ_family}'."
            )
        )

        targets_report[target_col] = {
            "champion_model_family": champ_family,
            "is_direct_champion_explanation": is_direct,
            "explanation_note": note,
            "top_10_mean_abs_shap": top_10,
            "local_explanation": {
                "timestamp_utc": latest_ts,
                "base_value": round(local_base, 4),
                "predicted_value": round(local_pred, 4),
                "top_contributions": local_contribs,
            },
        }
        logger.info(
            "SHAP %-25s | Top driver=%s (%.4f) | %s",
            target_col,
            next(iter(top_10.keys())),
            next(iter(top_10.values())),
            "Direct" if is_direct else f"Surrogate({champ_family})",
        )

    _plot_global_importance_grid(
        global_top_by_target,
        champion_map,
        output_dir / "01_global_importance_grid.png",
    )
    _plot_beeswarm_pair(
        beeswarm_data,
        feature_cols,
        output_dir / "02_temp_aqi_beeswarm.png",
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "explained_model_family": "random_forest",
        "n_background_samples": int(sample_n),
        "latest_explained_timestamp_utc": latest_ts,
        "targets": targets_report,
    }
    SHAP_SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved SHAP plots and summary JSON to %s", output_dir.as_posix())
    return summary


if __name__ == "__main__":
    report = run_shap_explainability()
    print(f"\n--- SHAP Explainability Complete (n={report['n_background_samples']}) ---")
    print(f"{'Target':<26} {'Champion':<15} {'Top SHAP Driver':<24} {'Mean |SHAP|':>11}")
    print("-" * 80)
    for target, info in report["targets"].items():
        top_feat, top_val = next(iter(info["top_10_mean_abs_shap"].items()))
        print(f"{target:<26} {info['champion_model_family']:<15} {top_feat:<24} {top_val:>11.4f}")