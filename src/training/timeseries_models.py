"""Statistical (SARIMAX) and Deep Learning (PyTorch LSTM) model families for AgentWeather."""

import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.feature_store.hopsworks_repo import read_features_from_hopsworks
from src.processing.features import (
    TARGET_COL_MAP,
    TARGET_SOURCE_COLS,
    split_features_into_train_and_inference,
)
from src.training.classical_models import MODELS_OUTPUT_DIR, clip_predictions
from src.training.eda_and_baseline import (
    chronological_train_val_split,
    compute_regression_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Suppress noisy optimizer iteration warnings while preserving real exceptions
warnings.filterwarnings("ignore", category=ConvergenceWarning)

TARGET_COLS = [TARGET_COL_MAP[col] for col in TARGET_SOURCE_COLS]

SARIMAX_MODELS_DIR = MODELS_OUTPUT_DIR / "sarimax"
LSTM_MODELS_DIR = MODELS_OUTPUT_DIR / "lstm"
TS_METRICS_OUTPUT_FILE = MODELS_OUTPUT_DIR / "timeseries_metrics.json"

SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL_ORDER = (1, 0, 0, 24)
SARIMAX_TRAIN_WINDOW_HOURS = 1440  # Trailing 60 days for fast, seasonal CPU fitting
SARIMAX_EVAL_STRIDE = 13           # Prime stride coprime to 24h -> covers all local hours

LSTM_SEQ_LEN = 24
LSTM_HIDDEN_SIZE = 32
LSTM_EPOCHS = 15
LSTM_BATCH_SIZE = 64
LSTM_LR = 1e-3

# 18 instantaneous + cyclical columns (LSTM builds temporal context via its 24h sequence window)
LSTM_INPUT_COLS = [
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "is_raining",
    "wind_speed_ms",
    "wind_deg",
    "aqi",
    "uv_index",
    "pm25",
    "pm10",
    "o3",
    "no2",
    "so2",
    "co",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]


def _set_reproducible_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _eval_with_circular_mae(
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


def _build_hourly_obs_series(features_df: pd.DataFrame, source_col: str) -> pd.Series:
    """Reindex a metric onto a strict 1-hour UTC grid using forward-fill only (no future leak)."""
    s = (
        features_df[["timestamp_utc", source_col]]
        .copy()
        .assign(timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True))
        .sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .set_index("timestamp_utc")[source_col]
        .astype(float)
    )
    full_grid = pd.date_range(s.index.min(), s.index.max(), freq="1h", tz="UTC")
    return s.reindex(full_grid).ffill()


def train_and_evaluate_sarimax(
    features_df: pd.DataFrame,
    val_split: pd.DataFrame,
    eval_stride: int = SARIMAX_EVAL_STRIDE,
    save_dir: Path = SARIMAX_MODELS_DIR,
) -> dict[str, Any]:
    """
    Fit one SARIMAX model per target strictly on pre-validation history and run
    leak-free rolling 24-hour-ahead evaluation with frozen weights.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    val_sorted = val_split.copy()
    val_sorted["timestamp_utc"] = pd.to_datetime(val_sorted["timestamp_utc"], utc=True)
    val_sorted = val_sorted.sort_values("timestamp_utc").reset_index(drop=True)

    val_start_ts = val_sorted["timestamp_utc"].min()
    train_end_ts = val_start_ts - pd.Timedelta(hours=1)
    eval_slice = val_sorted.iloc[::eval_stride].reset_index(drop=True)

    metrics_by_target: dict[str, Any] = {}

    for source_col in TARGET_SOURCE_COLS:
        target_col = TARGET_COL_MAP[source_col]
        obs_hourly = _build_hourly_obs_series(features_df, source_col)

        train_obs = obs_hourly.loc[:train_end_ts].tail(SARIMAX_TRAIN_WINDOW_HOURS)
        train_vals = train_obs.dropna().to_numpy(dtype=float)

        y_true = eval_slice[target_col].to_numpy(dtype=float)
        naive_preds = clip_predictions(target_col, eval_slice[source_col].to_numpy(dtype=float))
        naive_slice_metrics = _eval_with_circular_mae(target_col, y_true, naive_preds)

        is_constant = len(train_vals) < 48 or float(np.var(train_vals)) < 1e-9
        constant_val = float(np.mean(train_vals)) if len(train_vals) > 0 else 0.0
        used_order = SARIMAX_ORDER
        used_seasonal = SARIMAX_SEASONAL_ORDER
        fit_res = None
        param_names: list[str] | None = None

        if not is_constant:
            try:
                model = SARIMAX(
                    train_vals,
                    order=SARIMAX_ORDER,
                    seasonal_order=SARIMAX_SEASONAL_ORDER,
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit_res = model.fit(disp=False, maxiter=40)
                param_names = list(model.param_names)
            except (np.linalg.LinAlgError, ValueError) as exc:
                logger.warning(
                    "Seasonal SARIMAX failed for %s (%s); falling back to AR(1).",
                    target_col,
                    exc,
                )
                used_order = (1, 0, 0)
                used_seasonal = (0, 0, 0, 0)
                model = SARIMAX(
                    train_vals,
                    order=used_order,
                    seasonal_order=used_seasonal,
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit_res = model.fit(disp=False, maxiter=40)
                param_names = list(model.param_names)

        if is_constant or fit_res is None:
            raw_preds = np.full(len(eval_slice), constant_val, dtype=float)
        else:
            rolling_res = fit_res
            prev_ts = train_obs.index.max()
            preds_list: list[float] = []

            for _, row in eval_slice.iterrows():
                origin_ts = row["timestamp_utc"]
                if origin_ts > prev_ts:
                    chunk = obs_hourly.loc[
                        prev_ts + pd.Timedelta(hours=1) : origin_ts
                    ].to_numpy(dtype=float)
                    if len(chunk) > 0:
                        rolling_res = rolling_res.append(chunk, refit=False)
                    prev_ts = origin_ts

                fc_arr = np.asarray(rolling_res.forecast(steps=24), dtype=float)
                preds_list.append(fc_arr[-1] if np.isfinite(fc_arr[-1]) else constant_val)

            raw_preds = np.asarray(preds_list, dtype=float)

        clipped_preds = clip_predictions(target_col, raw_preds)
        sarimax_metrics = _eval_with_circular_mae(target_col, y_true, clipped_preds)

        naive_rmse = float(naive_slice_metrics["rmse"])
        sarimax_rmse = float(sarimax_metrics["rmse"])
        imp_pct = (
            round((naive_rmse - sarimax_rmse) / naive_rmse * 100.0, 2)
            if naive_rmse > 0.0
            else 0.0
        )

        # Save lightweight parameter artifact (< 5 KB) for Hopsworks Model Registry
        artifact = {
            "source_col": source_col,
            "target_col": target_col,
            "order": list(used_order),
            "seasonal_order": list(used_seasonal),
            "trend": "c",
            "is_constant_fallback": is_constant,
            "constant_value": constant_val,
            "params": None if (is_constant or fit_res is None) else fit_res.params.tolist(),
            "param_names": param_names,
            "train_window_hours": SARIMAX_TRAIN_WINDOW_HOURS,
            "fitted_end_utc": train_obs.index.max().isoformat(),
        }
        joblib.dump(artifact, save_dir / f"{target_col}.joblib")

        metrics_by_target[target_col] = {
            "sarimax": sarimax_metrics,
            "naive_same_slice": naive_slice_metrics,
            "eval_stride_hours": eval_stride,
            "rmse_improvement_vs_naive_pct": imp_pct,
            "beats_naive_rmse": bool(sarimax_rmse < naive_rmse),
            "order": list(used_order),
            "seasonal_order": list(used_seasonal),
        }
        logger.info(
            "SARIMAX %-25s | Naive(slice)=%.4f | SARIMAX=%.4f (%+.2f%%) | n=%d",
            target_col,
            naive_rmse,
            sarimax_rmse,
            imp_pct,
            len(y_true),
        )

    return metrics_by_target


class WeatherLSTM(nn.Module):
    """Compact 1-layer multi-output LSTM predicting all 8 targets 24 hours ahead."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        output_size: int = len(TARGET_COLS),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.fc(self.dropout(last_hidden))


def _build_contiguous_sequences(
    features_df: pd.DataFrame,
    x_scaler: StandardScaler,
    allowed_endpoints: dict[pd.Timestamp, np.ndarray],
    seq_len: int = LSTM_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]:
    """
    Build (N, seq_len, F) sliding windows using strictly contiguous hourly rows
    ending at timestamps present in allowed_endpoints.
    """
    missing_cols = [c for c in LSTM_INPUT_COLS if c not in features_df.columns]
    if missing_cols:
        raise KeyError(f"Missing LSTM input columns in features_df: {missing_cols}")

    df = (
        features_df[["timestamp_utc", *LSTM_INPUT_COLS]]
        .copy()
        .assign(timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True))
        .sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )

    scaled_x = x_scaler.transform(df[LSTM_INPUT_COLS].to_numpy(dtype=np.float32))
    timestamps = df["timestamp_utc"].tolist()
    expected_span = pd.Timedelta(hours=seq_len - 1)

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    ts_list: list[pd.Timestamp] = []

    for i in range(seq_len - 1, len(df)):
        end_ts = timestamps[i]
        if end_ts not in allowed_endpoints:
            continue
        start_ts = timestamps[i - seq_len + 1]
        if (end_ts - start_ts) != expected_span:
            continue  # Skip sequences straddling a multi-day data gap

        x_list.append(scaled_x[i - seq_len + 1 : i + 1])
        y_list.append(allowed_endpoints[end_ts])
        ts_list.append(end_ts)

    if not x_list:
        raise ValueError("Zero contiguous LSTM sequences built; inspect timestamp continuity.")

    return np.stack(x_list).astype(np.float32), np.stack(y_list).astype(np.float32), ts_list


def train_and_evaluate_lstm(
    features_df: pd.DataFrame,
    train_split: pd.DataFrame,
    val_split: pd.DataFrame,
    save_dir: Path = LSTM_MODELS_DIR,
) -> dict[str, Any]:
    """Train a compact 1-layer multi-output PyTorch LSTM on CPU with strict train-only scaling."""
    _set_reproducible_seed(42)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Fit scalers STRICTLY on training rows (zero validation leakage)
    x_scaler = StandardScaler()
    x_scaler.fit(train_split[LSTM_INPUT_COLS].to_numpy(dtype=np.float32))

    y_scaler = StandardScaler()
    y_scaler.fit(train_split[TARGET_COLS].to_numpy(dtype=np.float32))

    train_map = {
        row["timestamp_utc"]: row[TARGET_COLS].to_numpy(dtype=np.float32)
        for _, row in train_split.iterrows()
    }
    val_map = {
        row["timestamp_utc"]: row[TARGET_COLS].to_numpy(dtype=np.float32)
        for _, row in val_split.iterrows()
    }

    X_train_seq, y_train_raw, _ = _build_contiguous_sequences(features_df, x_scaler, train_map)
    X_val_seq, y_val_raw, val_ts_list = _build_contiguous_sequences(features_df, x_scaler, val_map)
    y_train_scaled = y_scaler.transform(y_train_raw).astype(np.float32)

    train_ds = TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.float32),
        torch.tensor(y_train_scaled, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=LSTM_BATCH_SIZE, shuffle=True)

    model = WeatherLSTM(
        input_size=len(LSTM_INPUT_COLS),
        hidden_size=LSTM_HIDDEN_SIZE,
        output_size=len(TARGET_COLS),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    criterion = nn.MSELoss()

    logger.info(
        "Training PyTorch LSTM on CPU: train_seqs=%d | val_seqs=%d | epochs=%d",
        len(X_train_seq),
        len(X_val_seq),
        LSTM_EPOCHS,
    )
    epoch_losses: list[float] = []
    model.train()
    for epoch in range(1, LSTM_EPOCHS + 1):
        batch_losses: list[float] = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))
        mean_loss = float(np.mean(batch_losses))
        epoch_losses.append(round(mean_loss, 5))
        if epoch in (1, 5, 10, LSTM_EPOCHS):
            logger.info("  Epoch %2d/%d | Train Scaled MSE = %.5f", epoch, LSTM_EPOCHS, mean_loss)

    # Evaluate once on untouched validation sequences
    model.eval()
    with torch.no_grad():
        val_preds_scaled = model(torch.tensor(X_val_seq, dtype=torch.float32)).numpy()

    val_preds_all = y_scaler.inverse_transform(val_preds_scaled)

    # Build aligned naive baseline on the exact same validation timestamps
    val_lookup = val_split.set_index("timestamp_utc")
    naive_rows = val_lookup.loc[val_ts_list]

    metrics_by_target: dict[str, Any] = {}
    for col_idx, source_col in enumerate(TARGET_SOURCE_COLS):
        target_col = TARGET_COL_MAP[source_col]
        y_true_col = y_val_raw[:, col_idx].astype(float)
        y_pred_col = clip_predictions(target_col, val_preds_all[:, col_idx])
        naive_col = clip_predictions(target_col, naive_rows[source_col].to_numpy(dtype=float))

        lstm_metrics = _eval_with_circular_mae(target_col, y_true_col, y_pred_col)
        naive_metrics = _eval_with_circular_mae(target_col, y_true_col, naive_col)

        naive_rmse = float(naive_metrics["rmse"])
        lstm_rmse = float(lstm_metrics["rmse"])
        imp_pct = (
            round((naive_rmse - lstm_rmse) / naive_rmse * 100.0, 2)
            if naive_rmse > 0.0
            else 0.0
        )

        metrics_by_target[target_col] = {
            "lstm": lstm_metrics,
            "naive_same_slice": naive_metrics,
            "rmse_improvement_vs_naive_pct": imp_pct,
            "beats_naive_rmse": bool(lstm_rmse < naive_rmse),
        }
        logger.info(
            "LSTM    %-25s | Naive=%.4f | LSTM=%.4f (%+.2f%%) | n=%d",
            target_col,
            naive_rmse,
            lstm_rmse,
            imp_pct,
            len(y_true_col),
        )

    # Persist model weights + scalers locally (ignored by Git; uploaded to Hopsworks on Day 12)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_cols": LSTM_INPUT_COLS,
            "target_cols": TARGET_COLS,
            "seq_len": LSTM_SEQ_LEN,
            "hidden_size": LSTM_HIDDEN_SIZE,
            "output_size": len(TARGET_COLS),
        },
        save_dir / "weather_lstm_24h.pt",
    )
    joblib.dump({"x_scaler": x_scaler, "y_scaler": y_scaler}, save_dir / "lstm_scalers.joblib")

    return {
        "train_sequences": int(len(X_train_seq)),
        "val_sequences": int(len(X_val_seq)),
        "train_loss_curve": epoch_losses,
        "input_cols": LSTM_INPUT_COLS,
        "target_cols": TARGET_COLS,
        "seq_len": LSTM_SEQ_LEN,
        "hidden_size": LSTM_HIDDEN_SIZE,
        "metrics_by_target": metrics_by_target,
    }


def run_timeseries_training_pipeline() -> dict[str, Any]:
    """Load Hopsworks features, train SARIMAX + PyTorch LSTM, and save evaluation JSON."""
    cfg = load_config(require_db=False)
    features_df = read_features_from_hopsworks(cfg)
    training_df, _ = split_features_into_train_and_inference(features_df)
    train_split, val_split = chronological_train_val_split(training_df, train_fraction=0.8)

    sarimax_results = train_and_evaluate_sarimax(features_df, val_split)
    lstm_results = train_and_evaluate_lstm(features_df, train_split, val_split)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_families": ["sarimax", "lstm_pytorch"],
        "val_start_utc": val_split["timestamp_utc"].min().isoformat(),
        "val_end_utc": val_split["timestamp_utc"].max().isoformat(),
        "sarimax_eval_stride_hours": SARIMAX_EVAL_STRIDE,
        "sarimax_metrics_by_target": sarimax_results,
        "lstm": lstm_results,
    }
    MODELS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TS_METRICS_OUTPUT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved time-series evaluation report to %s", TS_METRICS_OUTPUT_FILE.as_posix())
    return summary


if __name__ == "__main__":
    report = run_timeseries_training_pipeline()
    print("\n--- SARIMAX 24h-Ahead Validation (Prime Stride=13h, Apples-to-Apples vs Naive) ---")
    print(f"{'Target':<26} {'Naive':>8} {'SARIMAX':>8} {'vs Naive':>9} {'Beats?':>7}")
    print("-" * 64)
    for target, res in report["sarimax_metrics_by_target"].items():
        beat_str = "YES" if res["beats_naive_rmse"] else "NO"
        print(
            f"{target:<26} {res['naive_same_slice']['rmse']:>8.4f} "
            f"{res['sarimax']['rmse']:>8.4f} {res['rmse_improvement_vs_naive_pct']:>+8.2f}% {beat_str:>7}"
        )

    print(
        f"\n--- PyTorch LSTM Multi-Output Validation (val_seqs={report['lstm']['val_sequences']}) ---"
    )
    print(f"{'Target':<26} {'Naive':>8} {'LSTM':>8} {'vs Naive':>9} {'Beats?':>7}")
    print("-" * 64)
    for target, res in report["lstm"]["metrics_by_target"].items():
        beat_str = "YES" if res["beats_naive_rmse"] else "NO"
        print(
            f"{target:<26} {res['naive_same_slice']['rmse']:>8.4f} "
            f"{res['lstm']['rmse']:>8.4f} {res['rmse_improvement_vs_naive_pct']:>+8.2f}% {beat_str:>7}"
        )