"""Exploratory Data Analysis (EDA), purged chronological split, and 24h Naive Baseline."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless backend for Windows CLI and GitHub Actions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import load_config
from src.feature_store.hopsworks_repo import read_features_from_hopsworks
from src.processing.features import (
    TARGET_COL_MAP,
    TARGET_SOURCE_COLS,
    split_features_into_train_and_inference,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

EDA_OUTPUT_DIR = Path("artifacts/eda")

CORE_EDA_METRICS = [
    ("temp_c", "Temperature (°C)"),
    ("humidity_pct", "Humidity (%)"),
    ("aqi", "AQI (US-EPA)"),
    ("pm25", "PM2.5 (µg/m³)"),
    ("uv_index", "UV Index"),
    ("precip_mm", "Precipitation (mm)"),
    ("wind_speed_ms", "Wind Speed (m/s)"),
    ("wind_deg", "Wind Direction (°)"),
]

HEATMAP_COLS = [
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "wind_speed_ms",
    "aqi",
    "pm25",
    "pm10",
    "o3",
    "no2",
    "uv_index",
]


def safe_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Compute R² safely; return None when y_true has zero variance (e.g., all-dry split)."""
    if len(y_true) < 2 or float(np.var(y_true)) == 0.0:
        return None
    return round(float(r2_score(y_true, y_pred)), 4)


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Return RMSE, MAE, and safe R² for a target/prediction pair."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "r2": safe_r2_score(yt, yp),
        "target_std": round(float(np.std(yt)), 4),
        "n_samples": int(len(yt)),
    }


def chronological_train_val_split(
    training_df: pd.DataFrame,
    train_fraction: float = 0.8,
    purge_horizon_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split training_df chronologically into train and validation partitions with a
    purge gap so no training row's target timestamp falls inside the validation period.
    """
    df = training_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    split_idx = int(len(df) * train_fraction)
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError(f"Invalid split_idx={split_idx} for dataset length {len(df)}.")

    val_split = df.iloc[split_idx:].copy().reset_index(drop=True)
    raw_train = df.iloc[:split_idx].copy()

    val_start_ts = val_split["timestamp_utc"].min()
    if "target_timestamp_utc" in raw_train.columns:
        target_ts = pd.to_datetime(raw_train["target_timestamp_utc"], utc=True)
        train_split = raw_train[target_ts < val_start_ts].reset_index(drop=True)
    else:
        cutoff = val_start_ts - pd.Timedelta(hours=purge_horizon_hours)
        train_split = raw_train[raw_train["timestamp_utc"] < cutoff].reset_index(drop=True)

    purged_rows = len(raw_train) - len(train_split)
    logger.info(
        "Chronological split (%.0f/%.0f): train=%d rows (purged %d boundary rows) | val=%d rows (%s -> %s)",
        train_fraction * 100,
        (1.0 - train_fraction) * 100,
        len(train_split),
        purged_rows,
        len(val_split),
        val_split["timestamp_utc"].min(),
        val_split["timestamp_utc"].max(),
    )
    return train_split, val_split


def evaluate_naive_baseline(val_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """
    Evaluate the 24-hour naive persistence baseline on val_df.
    For target at t + 24h, the value from 24 hours earlier is the observation at t.
    """
    metrics_by_target: dict[str, dict[str, Any]] = {}
    for source_col in TARGET_SOURCE_COLS:
        target_col = TARGET_COL_MAP[source_col]
        res = compute_regression_metrics(val_df[target_col], val_df[source_col])

        if source_col == "wind_deg":
            raw_diff = np.abs(
                val_df[target_col].to_numpy(dtype=float)
                - val_df[source_col].to_numpy(dtype=float)
            )
            circular_diff = np.minimum(raw_diff, 360.0 - raw_diff)
            res["circular_mae_deg"] = round(float(np.mean(circular_diff)), 4)

        if source_col == "is_raining":
            res["positive_rate_val"] = round(float(val_df[target_col].mean()), 4)

        metrics_by_target[target_col] = res
    return metrics_by_target


def generate_eda_artifacts(
    features_df: pd.DataFrame,
    training_df: pd.DataFrame,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> dict[str, Any]:
    """Compute EDA statistics and render 4 headless PNG plots for the dashboard & report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = features_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    # Offset by +5h for Lahore PKT without depending on OS tzdata packages
    df["hour_pkt"] = (df["timestamp_utc"].dt.hour + 5) % 24
    df["year_month"] = df["timestamp_utc"].dt.strftime("%Y-%m")

    # 1. Distribution grid (2 x 4)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(
        "AgentWeather EDA — Feature Distributions (9-Month Dataset)",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (col, label) in zip(axes.flat, CORE_EDA_METRICS):
        ax.hist(df[col], bins=30, color="#2E86AB", edgecolor="white", alpha=0.88)
        ax.set_title(label, fontsize=11)
        ax.set_ylabel("Hours")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "01_distributions.png", dpi=130)
    plt.close(fig)

    # 2. Diurnal seasonality by local hour (PKT = UTC+5)
    diurnal = df.groupby("hour_pkt")[[c for c, _ in CORE_EDA_METRICS[:6]]].mean()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        "AgentWeather EDA — Average Diurnal Profile (Local Time, PKT)",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (col, label) in zip(axes.flat, CORE_EDA_METRICS[:6]):
        ax.plot(diurnal.index, diurnal[col], marker="o", linewidth=2, color="#D1495B")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Hour of Day (PKT)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "02_diurnal_seasonality.png", dpi=130)
    plt.close(fig)

    # 3. Monthly trends (means)
    monthly = df.groupby("year_month")[
        ["temp_c", "humidity_pct", "aqi", "pm25", "uv_index", "precip_mm"]
    ].mean()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        "AgentWeather EDA — Monthly Averages Across Backfill Window",
        fontsize=14,
        fontweight="bold",
    )
    plot_items = [
        ("temp_c", "Temperature (°C)"),
        ("humidity_pct", "Humidity (%)"),
        ("aqi", "AQI (US-EPA)"),
        ("pm25", "PM2.5 (µg/m³)"),
        ("uv_index", "UV Index"),
        ("precip_mm", "Avg Hourly Precip (mm)"),
    ]
    for ax, (col, label) in zip(axes.flat, plot_items):
        ax.bar(monthly.index, monthly[col], color="#4D908E", alpha=0.9)
        ax.set_title(label, fontsize=11)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "03_monthly_trends.png", dpi=130)
    plt.close(fig)

    # 4. Correlation heatmap across core metrics and pollutants
    corr = df[HEATMAP_COLS].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(HEATMAP_COLS)))
    ax.set_yticks(range(len(HEATMAP_COLS)))
    ax.set_xticklabels(HEATMAP_COLS, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(HEATMAP_COLS, fontsize=9)
    for i in range(len(HEATMAP_COLS)):
        for j in range(len(HEATMAP_COLS)):
            val = corr[i, j]
            text_color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(
        "AgentWeather EDA — Pearson Correlation Matrix",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "04_correlation_heatmap.png", dpi=130)
    plt.close(fig)

    # Structured summary JSON (stats + top 5 absolute correlations per 24h target)
    stats_summary: dict[str, dict[str, Any]] = {}
    for col, _ in CORE_EDA_METRICS:
        series = df[col]
        stats_summary[col] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 3),
            "std": round(float(series.std()), 3),
            "min": round(float(series.min()), 3),
            "p25": round(float(series.quantile(0.25)), 3),
            "median": round(float(series.median()), 3),
            "p75": round(float(series.quantile(0.75)), 3),
            "max": round(float(series.max()), 3),
            "skew": round(float(series.skew()), 3),
            "pct_zero": round(float((series == 0.0).mean() * 100.0), 2),
        }

    non_feature_cols = {
        "record_id",
        "city",
        "timestamp_utc",
        "target_timestamp_utc",
        *TARGET_COL_MAP.values(),
    }
    numeric_feature_cols = (
        training_df[[c for c in training_df.columns if c not in non_feature_cols]]
        .select_dtypes(include=[np.number])
        .columns.tolist()
    )
    top_correlations: dict[str, dict[str, float]] = {}
    for source_col in TARGET_SOURCE_COLS:
        target_col = TARGET_COL_MAP[source_col]
        corrs = training_df[numeric_feature_cols].corrwith(training_df[target_col]).dropna()
        top_5_idx = corrs.abs().sort_values(ascending=False).head(5).index
        top_correlations[target_col] = {k: round(float(corrs[k]), 4) for k in top_5_idx}

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_feature_rows": int(len(df)),
        "date_min_utc": df["timestamp_utc"].min().isoformat(),
        "date_max_utc": df["timestamp_utc"].max().isoformat(),
        "missing_values_total": int(df.isna().sum().sum()),
        "stats_by_metric": stats_summary,
        "top_5_correlated_features": top_correlations,
    }
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved 4 EDA PNG plots and eda_summary.json to %s", output_dir.as_posix())
    return summary


def run_eda_and_baseline() -> dict[str, Any]:
    """Read features from Hopsworks, run EDA, perform purged split, and log 24h Naive Baseline."""
    cfg = load_config(require_db=False)
    features_df = read_features_from_hopsworks(cfg)
    training_df, inference_df = split_features_into_train_and_inference(features_df)

    generate_eda_artifacts(features_df, training_df, output_dir=EDA_OUTPUT_DIR)

    train_split, val_split = chronological_train_val_split(training_df, train_fraction=0.8)
    baseline_results = evaluate_naive_baseline(val_split)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_family": "naive_persistence_24h",
        "train_rows": int(len(train_split)),
        "val_rows": int(len(val_split)),
        "inference_rows": int(len(inference_df)),
        "val_start_utc": val_split["timestamp_utc"].min().isoformat(),
        "val_end_utc": val_split["timestamp_utc"].max().isoformat(),
        "metrics": baseline_results,
    }
    EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = EDA_OUTPUT_DIR / "baseline_metrics.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved naive baseline benchmarks to %s", out_file.as_posix())
    return payload


if __name__ == "__main__":
    result = run_eda_and_baseline()
    print("\n--- 24-Hour Naive Baseline Validation Benchmarks (Must Beat in Days 10-12) ---")
    print(f"Train Rows: {result['train_rows']} | Val Rows: {result['val_rows']}")
    print(f"Val Window: {result['val_start_utc']} -> {result['val_end_utc']}\n")
    print(f"{'Target':<28} {'RMSE':>10} {'MAE':>10} {'R2':>10} {'Val Std':>10}")
    print("-" * 72)
    for target, m in result["metrics"].items():
        r2_str = "None" if m["r2"] is None else f"{m['r2']:.4f}"
        print(
            f"{target:<28} {m['rmse']:>10.4f} {m['mae']:>10.4f} {r2_str:>10} {m['target_std']:>10.4f}"
        )