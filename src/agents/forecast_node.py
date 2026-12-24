"""Node 1 (Forecast Agent): 24h multi-horizon predictions wired inside LangGraph."""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from langgraph.graph import END, START, StateGraph
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.agents.model_loader import LoadedChampion, load_all_champions
from src.agents.state import AgentWeatherState
from src.config import AppConfig, load_config
from src.feature_store.hopsworks_repo import (
    build_ledger_id,
    read_features_from_hopsworks,
    upsert_forecast_ledger,
)
from src.processing.features import TARGET_COL_MAP, TARGET_SOURCE_COLS
from src.training.classical_models import clip_predictions
from src.training.timeseries_models import _build_hourly_obs_series

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TARGET_COLS = [TARGET_COL_MAP[col] for col in TARGET_SOURCE_COLS]
METRIC_FROM_TARGET = {target: src for src, target in TARGET_COL_MAP.items()}
FORECAST_SNAPSHOT_FILE = Path("artifacts/forecasts/latest_forecast.json")
HORIZON_HOURS = 24
SARIMAX_WARMUP_HOURS = 720  # Trailing 30 days for fast Kalman state filtering


def _ensure_utc_hour(ts_value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(ts_value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.floor("h")


def _prepare_indexed_features(features_df: pd.DataFrame) -> pd.DataFrame:
    """Sort and deduplicate feature rows indexed by UTC hour."""
    df = features_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return (
        df.sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .set_index("timestamp_utc")
    )


def _predict_tabular_24h(
    champion: LoadedChampion,
    indexed_df: pd.DataFrame,
    issued_ts: pd.Timestamp,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Generate t+1h..t+24h forecasts from a 24h-ahead Ridge/RF model by scoring
    historical origins [issued_ts - 23h .. issued_ts] with zero future leakage.
    """
    warnings_out: list[str] = []
    feature_cols: list[str] = champion.metadata["feature_cols"]
    missing_cols = [c for c in feature_cols if c not in indexed_df.columns]
    if missing_cols:
        raise ValueError(f"{champion.target_col} missing required feature columns: {missing_cols}")

    origins = pd.date_range(
        end=issued_ts,
        periods=HORIZON_HOURS,
        freq="1h",
        tz="UTC",
    )
    past_only = indexed_df.loc[:issued_ts, feature_cols]
    missing_origins = int(len(origins.difference(past_only.index)))
    if missing_origins > 0:
        msg = (
            f"{champion.target_col} ({champion.model_family}): filled {missing_origins} "
            f"missing origin hour(s) via ffill/bfill prior to {issued_ts.isoformat()}."
        )
        logger.warning(msg)
        warnings_out.append(msg)

    full_grid = pd.date_range(past_only.index.min(), issued_ts, freq="1h", tz="UTC")
    aligned = past_only.reindex(full_grid).ffill().bfill().loc[origins]

    raw_preds = champion.estimator.predict(aligned[feature_cols])
    clipped = clip_predictions(champion.target_col, raw_preds)

    entries: list[dict[str, Any]] = []
    for k, (origin_ts, pred_val) in enumerate(zip(origins, clipped), start=1):
        target_ts = issued_ts + pd.Timedelta(hours=k)
        entries.append(
            {
                "horizon_hours": k,
                "feature_timestamp_utc": origin_ts.isoformat(),
                "target_timestamp_utc": target_ts.isoformat(),
                "predicted_value": round(float(pred_val), 4),
                "model_family": champion.model_family,
                "model_version": champion.version,
                "val_rmse_ref": champion.val_rmse_ref,
                "projection_mode": "shifted_origin_24h_model",
            }
        )
    return entries, warnings_out


def _predict_sarimax_24h(
    champion: LoadedChampion,
    features_df: pd.DataFrame,
    issued_ts: pd.Timestamp,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate native direct 1..24 step-ahead forecasts using frozen SARIMAX parameters."""
    warnings_out: list[str] = []
    artifact: dict[str, Any] = champion.estimator
    source_col = artifact["source_col"]

    obs_hourly = _build_hourly_obs_series(features_df, source_col).loc[:issued_ts]
    warmup = obs_hourly.tail(SARIMAX_WARMUP_HOURS).dropna()
    fallback_val = float(artifact["constant_value"]) if len(warmup) == 0 else float(warmup.iloc[-1])

    if artifact.get("is_constant_fallback") or not artifact.get("params") or len(warmup) < 48:
        raw_preds = np.full(
            HORIZON_HOURS,
            float(artifact.get("constant_value", fallback_val)),
            dtype=float,
        )
        if not artifact.get("is_constant_fallback"):
            msg = f"{champion.target_col} (sarimax): insufficient warmup rows; used constant fallback."
            logger.warning(msg)
            warnings_out.append(msg)
    else:
        model = SARIMAX(
            warmup.to_numpy(dtype=float),
            order=tuple(artifact["order"]),
            seasonal_order=tuple(artifact["seasonal_order"]),
            trend=artifact.get("trend", "c"),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        filtered = model.filter(np.asarray(artifact["params"], dtype=float))
        fc = np.asarray(filtered.forecast(steps=HORIZON_HOURS), dtype=float)
        raw_preds = np.where(np.isfinite(fc), fc, fallback_val)

    clipped = clip_predictions(champion.target_col, raw_preds)
    entries: list[dict[str, Any]] = []
    for k, pred_val in enumerate(clipped, start=1):
        target_ts = issued_ts + pd.Timedelta(hours=k)
        entries.append(
            {
                "horizon_hours": k,
                "feature_timestamp_utc": issued_ts.isoformat(),
                "target_timestamp_utc": target_ts.isoformat(),
                "predicted_value": round(float(pred_val), 4),
                "model_family": champion.model_family,
                "model_version": champion.version,
                "val_rmse_ref": champion.val_rmse_ref,
                "projection_mode": "native_direct_multistep",
            }
        )
    return entries, warnings_out


def _predict_lstm_24h(
    champion: LoadedChampion,
    indexed_df: pd.DataFrame,
    issued_ts: pd.Timestamp,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Generate t+1h..t+24h forecasts from the multi-output 24h-ahead PyTorch LSTM
    by scoring 24 trailing sequence windows ending at [issued_ts - 23h .. issued_ts].
    """
    warnings_out: list[str] = []
    input_cols: list[str] = champion.metadata["input_cols"]
    seq_len = int(champion.metadata["seq_len"])
    target_idx = int(champion.metadata["target_index"])
    assert champion.scalers is not None, "LSTM scalers missing from LoadedChampion."
    x_scaler = champion.scalers["x_scaler"]
    y_scaler = champion.scalers["y_scaler"]

    total_needed = seq_len + HORIZON_HOURS - 1  # 47 hours for seq_len=24, horizon=24
    required_grid = pd.date_range(end=issued_ts, periods=total_needed, freq="1h", tz="UTC")
    past_only = indexed_df.loc[:issued_ts, input_cols]
    missing_cnt = int(len(required_grid.difference(past_only.index)))
    if missing_cnt > 0:
        msg = (
            f"{champion.target_col} (lstm_pytorch): filled {missing_cnt} missing hour(s) "
            f"in {total_needed}h sequence buffer before {issued_ts.isoformat()}."
        )
        logger.warning(msg)
        warnings_out.append(msg)

    full_grid = pd.date_range(past_only.index.min(), issued_ts, freq="1h", tz="UTC")
    aligned = past_only.reindex(full_grid).ffill().bfill().loc[required_grid]
    scaled_x = x_scaler.transform(aligned[input_cols].to_numpy(dtype=np.float32))

    windows = np.stack(
        [scaled_x[k : k + seq_len] for k in range(HORIZON_HOURS)]
    ).astype(np.float32)

    champion.estimator.eval()
    with torch.no_grad():
        preds_scaled = champion.estimator(torch.tensor(windows, dtype=torch.float32)).numpy()

    preds_all = y_scaler.inverse_transform(preds_scaled)
    clipped = clip_predictions(champion.target_col, preds_all[:, target_idx])

    origins = pd.date_range(end=issued_ts, periods=HORIZON_HOURS, freq="1h", tz="UTC")
    entries: list[dict[str, Any]] = []
    for k, (origin_ts, pred_val) in enumerate(zip(origins, clipped), start=1):
        target_ts = issued_ts + pd.Timedelta(hours=k)
        entries.append(
            {
                "horizon_hours": k,
                "feature_timestamp_utc": origin_ts.isoformat(),
                "target_timestamp_utc": target_ts.isoformat(),
                "predicted_value": round(float(pred_val), 4),
                "model_family": champion.model_family,
                "model_version": champion.version,
                "val_rmse_ref": champion.val_rmse_ref,
                "projection_mode": "shifted_origin_24h_model",
            }
        )
    return entries, warnings_out


def build_forecast_ledger_dataframe(
    city: str,
    run_id: str,
    issued_ts: pd.Timestamp,
    forecasts: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    """Flatten state['forecasts'] into rows matching Hopsworks forecast_ledger_fg schema."""
    rows: list[dict[str, Any]] = []
    for metric, entries in forecasts.items():
        target_col = TARGET_COL_MAP[metric]
        for item in entries:
            target_ts = pd.Timestamp(item["target_timestamp_utc"])
            feature_ts = pd.Timestamp(item["feature_timestamp_utc"])
            rows.append(
                {
                    "ledger_id": build_ledger_id(city, issued_ts, target_ts, target_col),
                    "issued_at_utc": issued_ts,
                    "run_id": run_id,
                    "city": city,
                    "feature_timestamp_utc": feature_ts,
                    "target_timestamp_utc": target_ts,
                    "horizon_hours": int(item["horizon_hours"]),
                    "metric": metric,
                    "target_col": target_col,
                    "predicted_value": float(item["predicted_value"]),
                    "model_family": str(item["model_family"]),
                    "model_version": int(item["model_version"]),
                    "val_rmse_ref": float(item["val_rmse_ref"]),
                }
            )
    return pd.DataFrame(rows)


def _summarize_metric_curve(entries: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [float(e["predicted_value"]) for e in entries]
    return {
        "model_family": entries[0]["model_family"],
        "model_version": entries[0]["model_version"],
        "val_rmse_ref": entries[0]["val_rmse_ref"],
        "projection_mode": entries[0]["projection_mode"],
        "h1_value": round(vals[0], 4),
        "h24_value": round(vals[-1], 4),
        "min_24h": round(min(vals), 4),
        "max_24h": round(max(vals), 4),
        "mean_24h": round(sum(vals) / len(vals), 4),
    }


def make_forecast_agent_node(
    config: AppConfig,
    champions: dict[str, LoadedChampion] | None = None,
):
    """Factory returning the LangGraph Forecast Agent node bound to AppConfig."""

    def forecast_agent_node(state: AgentWeatherState) -> dict[str, Any]:
        node_errors: list[str] = []
        city = state.get("city") or config.city_name
        dry_run = bool(state.get("dry_run", False))

        features_df = read_features_from_hopsworks(config, city=city)
        if features_df.empty:
            raise RuntimeError(f"weather_features_fg returned zero rows for city='{city}'.")

        indexed_df = _prepare_indexed_features(features_df)
        issued_ts = _ensure_utc_hour(indexed_df.index.max())

        age_hours = (datetime.now(timezone.utc) - issued_ts.to_pydatetime()).total_seconds() / 3600.0
        if age_hours > 3.0:
            stale_msg = (
                f"Latest feature row ({issued_ts.isoformat()}) is {age_hours:.1f}h old; "
                "run `python -m src.ingestion.hourly_pipeline` for live forecasts."
            )
            logger.warning(stale_msg)
            node_errors.append(stale_msg)

        run_id = state.get("run_id") or f"run_{issued_ts.strftime('%Y%m%d%H')}"
        active_champions = champions if champions is not None else load_all_champions(config)

        forecasts: dict[str, list[dict[str, Any]]] = {}
        forecast_summary: dict[str, Any] = {}

        for target_col in TARGET_COLS:
            metric = METRIC_FROM_TARGET[target_col]
            champ = active_champions[target_col]

            if champ.model_family in ("ridge", "random_forest"):
                entries, w_list = _predict_tabular_24h(champ, indexed_df, issued_ts)
            elif champ.model_family == "sarimax":
                entries, w_list = _predict_sarimax_24h(champ, features_df, issued_ts)
            elif champ.model_family == "lstm_pytorch":
                entries, w_list = _predict_lstm_24h(champ, indexed_df, issued_ts)
            else:
                raise ValueError(
                    f"Unknown champion family '{champ.model_family}' for {target_col}"
                )

            node_errors.extend(w_list)
            forecasts[metric] = entries
            forecast_summary[metric] = _summarize_metric_curve(entries)

        ledger_df = build_forecast_ledger_dataframe(city, run_id, issued_ts, forecasts)
        rows_written = 0
        if not dry_run:
            rows_written = upsert_forecast_ledger(config, ledger_df, wait_for_job=True)
        else:
            logger.info("DRY RUN: skipped Hopsworks write (%d forecast rows ready).", len(ledger_df))

        snapshot = {
            "run_id": run_id,
            "city": city,
            "issued_at_utc": issued_ts.isoformat(),
            "dry_run": dry_run,
            "total_forecast_rows": int(len(ledger_df)),
            "ledger_rows_written": int(rows_written),
            "summary": forecast_summary,
            "forecasts": forecasts,
            "warnings": node_errors,
        }
        FORECAST_SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        FORECAST_SNAPSHOT_FILE.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        logger.info("Saved forecast snapshot to %s", FORECAST_SNAPSHOT_FILE.as_posix())

        return {
            "run_id": run_id,
            "city": city,
            "issued_at_utc": issued_ts.isoformat(),
            "forecasts": forecasts,
            "forecast_summary": forecast_summary,
            "ledger_rows_written": int(rows_written),
            "errors": node_errors,
        }

    return forecast_agent_node


def run_forecast_graph(dry_run: bool = False) -> AgentWeatherState:
    """Compile and execute the 1-node LangGraph Forecast workflow."""
    cfg = load_config(require_db=False)
    builder = StateGraph(AgentWeatherState)
    builder.add_node("forecast_agent", make_forecast_agent_node(cfg))
    builder.add_edge(START, "forecast_agent")
    builder.add_edge("forecast_agent", END)
    graph = builder.compile()

    initial_state: AgentWeatherState = {
        "city": cfg.city_name,
        "dry_run": dry_run,
        "errors": [],
    }
    return graph.invoke(initial_state)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgentWeather LangGraph Node 1 (Forecast Agent)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute 24h forecasts and save local JSON snapshot without writing to Hopsworks.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    final_state = run_forecast_graph(dry_run=args.dry_run)

    mode = "DRY RUN" if args.dry_run else "LIVE LEDGER WRITE"
    print(f"\n--- LangGraph Node 1: Forecast Agent ({mode}) ---")
    print(
        f"City: {final_state['city']} | Issued: {final_state['issued_at_utc']} | "
        f"Run ID: {final_state['run_id']} | Ledger Rows Written: {final_state['ledger_rows_written']}\n"
    )
    print(
        f"{'Metric':<15} {'Model':<15} {'Ver':>4} {'h+1':>9} {'h+24':>9} {'Min 24h':>9} {'Max 24h':>9} {'Mode':<24}"
    )
    print("-" * 100)
    for metric, s in final_state["forecast_summary"].items():
        print(
            f"{metric:<15} "
            f"{s['model_family']:<15} "
            f"v{s['model_version']:<3} "
            f"{s['h1_value']:>9.2f} "
            f"{s['h24_value']:>9.2f} "
            f"{s['min_24h']:>9.2f} "
            f"{s['max_24h']:>9.2f} "
            f"{s['projection_mode']:<24}"
        )
    if final_state.get("errors"):
        print(f"\nWarnings ({len(final_state['errors'])}):")
        for err in final_state["errors"]:
            print(f"  - {err}")