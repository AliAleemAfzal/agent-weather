"""Node 4 (Drift Agent): PSI/KS covariate drift, realized forecast drift, and cooldown-gated retrain."""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph
from scipy.stats import ks_2samp

from src.agents.state import AgentWeatherState
from src.config import AppConfig, load_config
from src.feature_store.hopsworks_repo import (
    build_drift_check_id,
    read_drift_logs,
    read_features_from_hopsworks,
    read_forecast_ledger,
    upsert_drift_logs,
)
from src.processing.features import split_features_into_train_and_inference
from src.training.eda_and_baseline import chronological_train_val_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DRIFT_SNAPSHOT_FILE = Path("artifacts/drift/latest_drift.json")

DATA_DRIFT_FEATURES = (
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "wind_speed_ms",
    "aqi",
    "pm25",
    "uv_index",
    "o3",
)
PERF_DRIFT_METRICS = (
    "aqi",
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "uv_index",
    "wind_speed_ms",
    "wind_deg",
    "is_raining",
)

RECENT_WINDOW_HOURS = 168          # Trailing 7 days for covariate drift check
PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25
KS_ALPHA = 0.01
KS_EFFECT_THRESHOLD = 0.20         # Combined with p-value to prevent large-n false alarms
MIN_PERF_MATCHED_ROWS = 12         # Minimum h+24 realized matches before flagging error drift
PERF_DRIFT_RATIO_THRESHOLD = 1.35  # realized_rmse >= 1.35x validation reference RMSE
RETRAIN_COOLDOWN_HOURS = 24
STALE_DATA_THRESHOLD_HOURS = 3.0


def compute_psi(
    ref_vals: np.ndarray,
    curr_vals: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> tuple[float, str]:
    """Compute Population Stability Index using reference quantiles and infinite outer edges."""
    ref = np.asarray(ref_vals, dtype=float)
    curr = np.asarray(curr_vals, dtype=float)
    ref = ref[np.isfinite(ref)]
    curr = curr[np.isfinite(curr)]

    if len(ref) < 20 or len(curr) < 10:
        return 0.0, "insufficient_samples"

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        # Constant reference feature (e.g., dry precip_mm); KS-test captures emerging variance
        return 0.0, "constant_reference"

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    curr_counts, _ = np.histogram(curr, bins=edges)

    p_ref = np.clip(ref_counts / max(float(ref_counts.sum()), 1.0), eps, None)
    p_ref /= p_ref.sum()
    p_curr = np.clip(curr_counts / max(float(curr_counts.sum()), 1.0), eps, None)
    p_curr /= p_curr.sum()

    psi = float(np.sum((p_curr - p_ref) * np.log(p_curr / p_ref)))
    return round(max(psi, 0.0), 4), "ok"


def evaluate_data_drift(
    features_df: pd.DataFrame,
    city: str,
    run_id: str,
    checked_at_utc: str,
    recent_hours: int = RECENT_WINDOW_HOURS,
) -> list[dict[str, Any]]:
    """Compare trailing 7 days against the 80% historical training split using PSI + KS-test."""
    df = features_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")

    training_df, _ = split_features_into_train_and_inference(df)
    if len(training_df) >= 100:
        ref_df, _ = chronological_train_val_split(training_df, train_fraction=0.8)
        ref_source = "train_split_80pct"
    else:
        cutoff = max(1, int(len(df) * 0.8))
        ref_df = df.iloc[:cutoff]
        ref_source = "fallback_head_80pct"

    latest_ts = df["timestamp_utc"].max()
    window_start = latest_ts - pd.Timedelta(hours=recent_hours - 1)
    curr_df = df[df["timestamp_utc"] >= window_start]

    rows: list[dict[str, Any]] = []
    for col in DATA_DRIFT_FEATURES:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue

        ref_vals = ref_df[col].to_numpy(dtype=float)
        curr_vals = curr_df[col].to_numpy(dtype=float)
        ref_clean = ref_vals[np.isfinite(ref_vals)]
        curr_clean = curr_vals[np.isfinite(curr_vals)]

        psi_val, psi_note = compute_psi(ref_clean, curr_clean)
        if len(ref_clean) >= 20 and len(curr_clean) >= 10:
            ks_res = ks_2samp(ref_clean, curr_clean)
            ks_stat = round(float(ks_res.statistic), 4)
            ks_pval = round(float(ks_res.pvalue), 6)
        else:
            ks_stat, ks_pval = 0.0, 1.0

        ks_flagged = (ks_pval < KS_ALPHA) and (ks_stat >= KS_EFFECT_THRESHOLD)
        if psi_val >= PSI_SIGNIFICANT_THRESHOLD:
            status = "significant_drift"
            detected = 1
        elif psi_val >= PSI_MODERATE_THRESHOLD or ks_flagged:
            status = "moderate_drift"
            detected = 1 if ks_flagged and psi_val >= PSI_MODERATE_THRESHOLD else 0
        else:
            status = "no_drift"
            detected = 0

        ref_mean = float(np.mean(ref_clean)) if len(ref_clean) else 0.0
        curr_mean = float(np.mean(curr_clean)) if len(curr_clean) else 0.0
        note = (
            f"ref={ref_source} mean={ref_mean:.2f} | curr_{recent_hours}h mean={curr_mean:.2f}"
            + (f" ({psi_note})" if psi_note != "ok" else "")
        )

        rows.append(
            {
                "drift_id": build_drift_check_id(city, run_id, "data_drift", col),
                "checked_at_utc": checked_at_utc,
                "run_id": run_id,
                "city": city,
                "check_type": "data_drift",
                "target_name": col,
                "status": status,
                "drift_detected": detected,
                "psi_score": psi_val,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pval,
                "realized_rmse": 0.0,
                "ref_rmse": 0.0,
                "rmse_ratio": 0.0,
                "ref_sample_count": int(len(ref_clean)),
                "curr_sample_count": int(len(curr_clean)),
                "retrain_action": "n/a",
                "retrain_triggered": 0,
                "notes": note[:300],
            }
        )

    return rows


def evaluate_performance_drift(
    features_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    city: str,
    run_id: str,
    checked_at_utc: str,
) -> list[dict[str, Any]]:
    """Join forecast_ledger_fg to realized actuals and flag h+24 RMSE degradation >= 1.35x."""
    actuals = features_df.copy()
    actuals["timestamp_utc"] = pd.to_datetime(actuals["timestamp_utc"], utc=True)
    actuals = actuals.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")

    clean_ledger = ledger_df.copy()
    if not clean_ledger.empty:
        clean_ledger["target_timestamp_utc"] = pd.to_datetime(clean_ledger["target_timestamp_utc"], utc=True)
        clean_ledger = clean_ledger[clean_ledger["model_family"] != "smoke_test"]

    rows: list[dict[str, Any]] = []
    for metric in PERF_DRIFT_METRICS:
        if metric not in actuals.columns:
            continue

        if clean_ledger.empty:
            merged = pd.DataFrame()
        else:
            m_ledger = clean_ledger[clean_ledger["metric"] == metric]
            if m_ledger.empty:
                merged = pd.DataFrame()
            else:
                merged = pd.merge(
                    m_ledger,
                    actuals[["timestamp_utc", metric]].rename(
                        columns={"timestamp_utc": "target_timestamp_utc", metric: "actual_value"}
                    ),
                    on="target_timestamp_utc",
                    how="inner",
                )

        if merged.empty:
            rows.append(
                {
                    "drift_id": build_drift_check_id(city, run_id, "perf_drift", metric),
                    "checked_at_utc": checked_at_utc,
                    "run_id": run_id,
                    "city": city,
                    "check_type": "perf_drift",
                    "target_name": metric,
                    "status": "no_matched_actuals",
                    "drift_detected": 0,
                    "psi_score": 0.0,
                    "ks_stat": 0.0,
                    "ks_pvalue": 1.0,
                    "realized_rmse": 0.0,
                    "ref_rmse": 0.0,
                    "rmse_ratio": 0.0,
                    "ref_sample_count": 0,
                    "curr_sample_count": 0,
                    "retrain_action": "n/a",
                    "retrain_triggered": 0,
                    "notes": "No issued forecasts have reached realized timestamps yet.",
                }
            )
            continue

        h24_df = merged[merged["horizon_hours"] == 24]
        all_err = merged["actual_value"].to_numpy(dtype=float) - merged["predicted_value"].to_numpy(dtype=float)
        all_rmse = float(np.sqrt(np.mean(all_err ** 2)))
        ref_rmse = float(merged["val_rmse_ref"].median())

        if len(h24_df) >= MIN_PERF_MATCHED_ROWS and ref_rmse > 0.0:
            err_24 = h24_df["actual_value"].to_numpy(dtype=float) - h24_df["predicted_value"].to_numpy(dtype=float)
            realized_rmse = float(np.sqrt(np.mean(err_24 ** 2)))
            ref_rmse = float(h24_df["val_rmse_ref"].median())
            ratio = realized_rmse / ref_rmse if ref_rmse > 0.0 else 0.0
            detected = 1 if ratio >= PERF_DRIFT_RATIO_THRESHOLD else 0
            status = "performance_drift" if detected else "ok"
            note = f"h24_matched={len(h24_df)} | all_horizons_matched={len(merged)} (all_rmse={all_rmse:.3f})"
            matched_count = int(len(h24_df))
        else:
            realized_rmse = all_rmse
            ratio = (all_rmse / ref_rmse) if ref_rmse > 0.0 else 0.0
            detected = 0
            status = "insufficient_h24_actuals"
            note = (
                f"h24_matched={len(h24_df)} (<{MIN_PERF_MATCHED_ROWS} required); "
                f"all_horizons_matched={len(merged)} (preview all_rmse={all_rmse:.3f})"
            )
            matched_count = int(len(merged))

        rows.append(
            {
                "drift_id": build_drift_check_id(city, run_id, "perf_drift", metric),
                "checked_at_utc": checked_at_utc,
                "run_id": run_id,
                "city": city,
                "check_type": "perf_drift",
                "target_name": metric,
                "status": status,
                "drift_detected": detected,
                "psi_score": 0.0,
                "ks_stat": 0.0,
                "ks_pvalue": 1.0,
                "realized_rmse": round(realized_rmse, 4),
                "ref_rmse": round(ref_rmse, 4),
                "rmse_ratio": round(ratio, 4),
                "ref_sample_count": int(len(h24_df)),
                "curr_sample_count": matched_count,
                "retrain_action": "n/a",
                "retrain_triggered": 0,
                "notes": note[:300],
            }
        )

    return rows


def _is_in_retrain_cooldown(
    config: AppConfig,
    city: str,
    cooldown_hours: int = RETRAIN_COOLDOWN_HOURS,
) -> tuple[bool, str | None]:
    """Check Hopsworks drift_logs_fg to prevent repeated retraining inside cooldown_hours."""
    history = read_drift_logs(config, city=city)
    if history.empty:
        return False, None
    triggered = history[(history["check_type"] == "overall") & (history["retrain_triggered"] == 1)]
    if triggered.empty:
        return False, None
    last_ts = triggered["checked_at_utc"].max()
    age_h = (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds() / 3600.0
    if age_h < cooldown_hours:
        return True, last_ts.isoformat()
    return False, last_ts.isoformat()


def _execute_retrain_pipeline() -> str:
    """Lazy-import and run Days 9-12 training + Hopsworks promotion gate."""
    from src.training.classical_models import run_classical_training_pipeline
    from src.training.eda_and_baseline import run_eda_and_baseline
    from src.training.registry_gate import run_registry_promotion_gate
    from src.training.timeseries_models import run_timeseries_training_pipeline

    logger.info("Starting automated retrain cycle (EDA/Baseline -> Classical -> TimeSeries -> Registry Gate)...")
    run_eda_and_baseline()
    run_classical_training_pipeline()
    run_timeseries_training_pipeline()
    manifest = run_registry_promotion_gate(dry_run=False)
    promoted = sum(1 for info in manifest["targets"].values() if info["action"] == "PROMOTED")
    total = len(manifest["targets"])
    return f"triggered_promoted_{promoted}_of_{total}"


def make_drift_agent_node(
    config: AppConfig,
    allow_retrain: bool = False,
    force_retrain: bool = False,
):
    """Factory returning LangGraph Node 4 (Drift Agent) bound to AppConfig."""

    def drift_agent_node(state: AgentWeatherState) -> dict[str, Any]:
        node_errors: list[str] = []
        city = state.get("city") or config.city_name
        issued_at_utc = state.get("issued_at_utc") or datetime.now(timezone.utc).isoformat()
        run_id = state.get("run_id") or f"run_{pd.Timestamp(issued_at_utc).strftime('%Y%m%d%H')}"
        dry_run = bool(state.get("dry_run", False))
        checked_at_utc = datetime.now(timezone.utc).isoformat()

        features_df = read_features_from_hopsworks(config, city=city)
        if features_df.empty:
            raise RuntimeError(f"weather_features_fg returned 0 rows for drift check ({city}).")

        latest_feat_ts = pd.to_datetime(features_df["timestamp_utc"], utc=True).max()
        data_age_hours = (datetime.now(timezone.utc) - latest_feat_ts.to_pydatetime()).total_seconds() / 3600.0
        if data_age_hours > STALE_DATA_THRESHOLD_HOURS:
            msg = f"Drift Agent warning: newest feature row is {data_age_hours:.1f}h old ({latest_feat_ts.isoformat()})."
            logger.warning(msg)
            node_errors.append(msg)

        try:
            ledger_df = read_forecast_ledger(config, city=city)
        except Exception as exc:
            msg = f"Could not read forecast_ledger_fg for perf drift ({exc}); running data drift only."
            logger.warning(msg)
            node_errors.append(msg)
            ledger_df = pd.DataFrame()

        data_rows = evaluate_data_drift(features_df, city, run_id, checked_at_utc)
        perf_rows = evaluate_performance_drift(features_df, ledger_df, city, run_id, checked_at_utc)

        data_drifted = [r["target_name"] for r in data_rows if r["drift_detected"] == 1]
        perf_drifted = [r["target_name"] for r in perf_rows if r["drift_detected"] == 1]
        overall_detected = bool(data_drifted or perf_drifted)

        retrain_triggered = False
        retrain_action = "none"

        if overall_detected or force_retrain:
            if not allow_retrain and not force_retrain:
                retrain_action = "recommended_flag_off"
            elif dry_run:
                retrain_action = "skipped_dry_run"
            else:
                in_cooldown = False
                last_retrain_iso = None
                if not force_retrain:
                    try:
                        in_cooldown, last_retrain_iso = _is_in_retrain_cooldown(config, city)
                    except Exception as exc:
                        node_errors.append(f"Cooldown lookup failed ({exc}); proceeding cautiously.")

                if in_cooldown:
                    retrain_action = "skipped_cooldown"
                    logger.info("Drift detected, but retrain skipped due to cooldown (last=%s).", last_retrain_iso)
                else:
                    try:
                        retrain_action = _execute_retrain_pipeline()
                        retrain_triggered = True
                    except Exception as exc:
                        retrain_action = "triggered_failed"
                        err_msg = f"Automated retrain failed: {exc}"
                        logger.exception(err_msg)
                        node_errors.append(err_msg)

        overall_status = (
            "performance_and_data_drift"
            if (data_drifted and perf_drifted)
            else "performance_drift"
            if perf_drifted
            else "data_drift_detected"
            if data_drifted
            else "stable"
        )
        max_psi = max((r["psi_score"] for r in data_rows), default=0.0)
        max_ks = max((r["ks_stat"] for r in data_rows), default=0.0)
        max_ratio = max((r["rmse_ratio"] for r in perf_rows if r["check_type"] == "perf_drift"), default=0.0)

        overall_row = {
            "drift_id": build_drift_check_id(city, run_id, "overall", "system"),
            "checked_at_utc": checked_at_utc,
            "run_id": run_id,
            "city": city,
            "check_type": "overall",
            "target_name": "system",
            "status": overall_status,
            "drift_detected": 1 if overall_detected else 0,
            "psi_score": round(max_psi, 4),
            "ks_stat": round(max_ks, 4),
            "ks_pvalue": 0.0,
            "realized_rmse": 0.0,
            "ref_rmse": 0.0,
            "rmse_ratio": round(max_ratio, 4),
            "ref_sample_count": int(data_rows[0]["ref_sample_count"]) if data_rows else 0,
            "curr_sample_count": int(data_rows[0]["curr_sample_count"]) if data_rows else 0,
            "retrain_action": retrain_action,
            "retrain_triggered": 1 if retrain_triggered else 0,
            "notes": (
                f"data_drifted={data_drifted or 'none'} | perf_drifted={perf_drifted or 'none'} | "
                f"data_age_h={data_age_hours:.1f}"
            )[:300],
        }

        all_rows = data_rows + perf_rows + [overall_row]
        if not dry_run:
            upsert_drift_logs(config, pd.DataFrame(all_rows), wait_for_job=True)
        else:
            logger.info("DRY RUN: skipped drift_logs_fg write (%d rows ready).", len(all_rows))

        drift_summary = {
            "run_id": run_id,
            "city": city,
            "checked_at_utc": checked_at_utc,
            "latest_feature_ts_utc": latest_feat_ts.isoformat(),
            "data_age_hours": round(data_age_hours, 2),
            "overall_status": overall_status,
            "drift_detected": overall_detected,
            "data_drifted_features": data_drifted,
            "perf_drifted_metrics": perf_drifted,
            "max_psi": round(max_psi, 4),
            "retrain_action": retrain_action,
            "retrain_triggered": retrain_triggered,
        }
        snapshot = {
            **drift_summary,
            "dry_run": dry_run,
            "data_drift": data_rows,
            "perf_drift": perf_rows,
        }
        DRIFT_SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        DRIFT_SNAPSHOT_FILE.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        logger.info(
            "Saved drift snapshot (status=%s, max_psi=%.4f, retrain=%s) to %s",
            overall_status,
            max_psi,
            retrain_action,
            DRIFT_SNAPSHOT_FILE.as_posix(),
        )

        return {
            "drift_status": drift_summary,
            "retrain_triggered": retrain_triggered,
            "errors": node_errors,
        }

    return drift_agent_node


def run_standalone_drift_graph(
    dry_run: bool = False,
    allow_retrain: bool = False,
    force_retrain: bool = False,
) -> AgentWeatherState:
    """Compile and execute Node 4 (Drift Agent) standalone for fast testing."""
    cfg = load_config(require_db=False)
    builder = StateGraph(AgentWeatherState)
    builder.add_node(
        "drift_agent",
        make_drift_agent_node(cfg, allow_retrain=allow_retrain, force_retrain=force_retrain),
    )
    builder.add_edge(START, "drift_agent")
    builder.add_edge("drift_agent", END)
    graph = builder.compile()
    return graph.invoke({"city": cfg.city_name, "dry_run": dry_run, "errors": []})


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentWeather LangGraph Node 4 (Drift Agent).")
    parser.add_argument("--dry-run", action="store_true", help="Skip Hopsworks write while saving latest_drift.json.")
    parser.add_argument("--allow-retrain", action="store_true", help="Permit automated retraining if drift fires outside cooldown.")
    parser.add_argument("--force-retrain", action="store_true", help="Bypass cooldown and trigger retraining immediately.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    state_out = run_standalone_drift_graph(
        dry_run=args.dry_run,
        allow_retrain=args.allow_retrain,
        force_retrain=args.force_retrain,
    )
    snap = json.loads(DRIFT_SNAPSHOT_FILE.read_text(encoding="utf-8"))

    print(f"\n--- LangGraph Node 4: Drift Agent ({'DRY RUN' if args.dry_run else 'LIVE DRIFT LOGS WRITE'}) ---")
    print(
        f"City: {snap['city']} | Status: {snap['overall_status']} | Max PSI: {snap['max_psi']:.4f} | "
        f"Data Age: {snap['data_age_hours']:.1f}h | Retrain: {snap['retrain_action']}\n"
    )
    print(f"{'Feature':<16} {'PSI':>8} {'KS D':>8} {'KS p-val':>10} {'Status':<20} {'Flag':>5}")
    print("-" * 74)
    for r in snap["data_drift"]:
        print(
            f"{r['target_name']:<16} {r['psi_score']:>8.4f} {r['ks_stat']:>8.4f} "
            f"{r['ks_pvalue']:>10.6f} {r['status']:<20} {'YES' if r['drift_detected'] else 'no':>5}"
        )

    print("\nPerformance Drift (forecast_ledger_fg vs realized actuals):")
    for r in snap["perf_drift"]:
        print(
            f"  {r['target_name']:<15} | {r['status']:<25} | n={r['curr_sample_count']:>4} | "
            f"RMSE={r['realized_rmse']:.3f} vs ref={r['ref_rmse']:.3f} (ratio={r['rmse_ratio']:.2f}x)"
        )