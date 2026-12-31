"""Hopsworks Feature Store repository for AgentWeather features and read operations."""

import importlib.machinery
import logging
import sys
import types
from typing import Any


def _install_confluent_kafka_stub() -> None:
    """Bypass eager confluent_kafka import if Windows Application Control blocks cimpl."""
    try:
        import confluent_kafka  # noqa: F401
        return
    except ImportError as exc:
        msg = str(exc)
        if "cimpl" not in msg and "Application Control" not in msg:
            raise

    class _UnavailableKafka(Exception):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "confluent_kafka is blocked by Windows Application Control on this machine."
            )

    def _make_mod(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)

        def __getattr__(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _UnavailableKafka

        mod.__getattr__ = __getattr__
        return mod

    for mod_name in (
        "confluent_kafka",
        "confluent_kafka.admin",
        "confluent_kafka.avro",
        "confluent_kafka.error",
        "confluent_kafka.cimpl",
        "confluent_kafka._model",
        "confluent_kafka.schema_registry",
        "confluent_kafka.schema_registry.avro",
        "confluent_kafka.serialization",
    ):
        sys.modules[mod_name] = _make_mod(mod_name)


_install_confluent_kafka_stub()

import hopsworks  # noqa: E402
import numpy as np
import pandas as pd  # noqa: E402
from src.config import AppConfig, load_config  # noqa: E402
from src.db.postgres_repo import fetch_observations_df  # noqa: E402
from src.processing.features import build_feature_dataframe  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

FEATURE_GROUP_NAME = "weather_features_fg"
FEATURE_GROUP_VERSION = 1


def connect_hopsworks(config: AppConfig) -> tuple[Any, Any]:
    """Authenticate with Hopsworks Serverless and return (project, feature_store)."""
    project = hopsworks.login(
        host=config.hopsworks_host,
        api_key_value=config.hopsworks_api_key,
        project=config.hopsworks_project,
    )
    fs = project.get_feature_store()
    return project, fs


def prepare_for_feature_store(features_df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic composite primary key and verify Hopsworks-compatible dtypes."""
    df = features_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    # Composite primary key prevents Hudi collisions and guarantees idempotent upserts
    city_slug = df["city"].str.lower().str.replace(r"\s+", "_", regex=True)
    ts_slug = df["timestamp_utc"].dt.strftime("%Y%m%d%H")
    df["record_id"] = city_slug + "_" + ts_slug

    lead_cols = ["record_id", "city", "timestamp_utc"]
    other_cols = [c for c in df.columns if c not in lead_cols]
    df = df[lead_cols + other_cols]

    if int(df.isna().sum().sum()) > 0:
        raise ValueError("Cannot insert DataFrame with NaN values into weather_features_fg.")

    return df


def upsert_features_to_hopsworks(
    config: AppConfig,
    features_df: pd.DataFrame,
    wait_for_job: bool = True,
) -> int:
    """Create or retrieve weather_features_fg and upsert engineered feature rows."""
    prepared_df = prepare_for_feature_store(features_df)
    _, fs = connect_hopsworks(config)

    fg = fs.get_or_create_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION,
        description="Hourly fused weather, air quality, and leak-free time-series features.",
        primary_key=["record_id"],
        event_time="timestamp_utc",
        online_enabled=False,
        time_travel_format="HUDI",
    )

    logger.info(
        "Inserting %d rows (%d columns) into %s v%d...",
        len(prepared_df),
        prepared_df.shape[1],
        FEATURE_GROUP_NAME,
        FEATURE_GROUP_VERSION,
    )
    fg.insert(prepared_df, write_options={"wait_for_job": wait_for_job})
    logger.info("Successfully upserted %d feature rows to Hopsworks.", len(prepared_df))
    return len(prepared_df)


def read_features_from_hopsworks(config: AppConfig, city: str | None = None) -> pd.DataFrame:
    """Read materialized feature rows from Hopsworks Feature Store sorted chronologically."""
    _, fs = connect_hopsworks(config)
    fg = fs.get_feature_group(name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION)
    df = fg.read()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    target_city = city or config.city_name
    df = (
        df[df["city"] == target_city]
        .sort_values("timestamp_utc")
        .drop_duplicates(subset=["record_id"], keep="last")
        .reset_index(drop=True)
    )
    logger.info("Read %d feature rows for %s from Hopsworks.", len(df), target_city)
    return df


FORECAST_LEDGER_FG_NAME = "forecast_ledger_fg"
FORECAST_LEDGER_FG_VERSION = 1

FORECAST_LEDGER_COLS = [
    "ledger_id",
    "issued_at_utc",
    "run_id",
    "city",
    "feature_timestamp_utc",
    "target_timestamp_utc",
    "horizon_hours",
    "metric",
    "target_col",
    "predicted_value",
    "model_family",
    "model_version",
    "val_rmse_ref",
]


def _ensure_utc_timestamp(ts_value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(ts_value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def build_ledger_id(
    city: str,
    issued_at_utc: Any,
    target_timestamp_utc: Any,
    target_col: str,
) -> str:
    """Create a deterministic idempotent primary key for one issued forecast record."""
    city_slug = city.strip().lower().replace(" ", "_")
    issued_slug = _ensure_utc_timestamp(issued_at_utc).strftime("%Y%m%d%H")
    target_slug = _ensure_utc_timestamp(target_timestamp_utc).strftime("%Y%m%d%H")
    return f"{city_slug}_{issued_slug}_{target_slug}_{target_col}"


def prepare_forecast_ledger_df(records_df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and enforce strict Hopsworks-safe dtypes for forecast_ledger_fg."""
    missing = [c for c in FORECAST_LEDGER_COLS if c not in records_df.columns]
    if missing:
        raise ValueError(f"forecast_ledger DataFrame missing required columns: {missing}")

    df = records_df[FORECAST_LEDGER_COLS].copy()
    if df.empty:
        return df

    for ts_col in ("issued_at_utc", "feature_timestamp_utc", "target_timestamp_utc"):
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)

    for str_col in ("ledger_id", "run_id", "city", "metric", "target_col", "model_family"):
        df[str_col] = df[str_col].astype(str)

    for int_col in ("horizon_hours", "model_version"):
        df[int_col] = df[int_col].astype("int64")

    for float_col in ("predicted_value", "val_rmse_ref"):
        df[float_col] = df[float_col].astype("float64")

    if int(df.isna().sum().sum()) > 0:
        raise ValueError("Cannot insert NaN values into forecast_ledger_fg.")

    return df


def upsert_forecast_ledger(
    config: AppConfig,
    records_df: pd.DataFrame,
    wait_for_job: bool = True,
) -> int:
    """Create or retrieve forecast_ledger_fg and idempotently insert forecast records."""
    prepared_df = prepare_forecast_ledger_df(records_df)
    if prepared_df.empty:
        logger.warning("Empty forecast_ledger batch; skipping Hopsworks insert.")
        return 0

    _, fs = connect_hopsworks(config)
    fg = fs.get_or_create_feature_group(
        name=FORECAST_LEDGER_FG_NAME,
        version=FORECAST_LEDGER_FG_VERSION,
        description="Audit ledger logging every hourly 24h-ahead model forecast and champion metadata.",
        primary_key=["ledger_id"],
        event_time="issued_at_utc",
        online_enabled=False,
        time_travel_format="HUDI",
    )
    fg.insert(prepared_df, write_options={"wait_for_job": wait_for_job})
    logger.info(
        "Upserted %d rows into %s v%d.",
        len(prepared_df),
        FORECAST_LEDGER_FG_NAME,
        FORECAST_LEDGER_FG_VERSION,
    )
    return len(prepared_df)


def read_forecast_ledger(
    config: AppConfig,
    city: str | None = None,
) -> pd.DataFrame:
    """Read forecast_ledger_fg from Hopsworks, returning an empty typed frame on cold start."""
    _, fs = connect_hopsworks(config)
    try:
        fg = fs.get_feature_group(
            name=FORECAST_LEDGER_FG_NAME,
            version=FORECAST_LEDGER_FG_VERSION,
        )
    except Exception as exc:
        err_text = str(exc).lower()
        if "404" in err_text or "not found" in err_text or "does not exist" in err_text:
            logger.info("forecast_ledger_fg not created yet; returning empty DataFrame.")
            return pd.DataFrame(columns=FORECAST_LEDGER_COLS)
        raise

    if fg is None:
        return pd.DataFrame(columns=FORECAST_LEDGER_COLS)

    df = fg.read()
    if df.empty:
        return pd.DataFrame(columns=FORECAST_LEDGER_COLS)

    for ts_col in ("issued_at_utc", "feature_timestamp_utc", "target_timestamp_utc"):
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)

    if city:
        df = df[df["city"] == city]

    return (
        df.sort_values(["issued_at_utc", "target_timestamp_utc", "metric"])
        .drop_duplicates(subset=["ledger_id"], keep="last")
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    cfg = load_config()
    raw_df = fetch_observations_df(cfg.database_url, cfg.city_name)
    feat_df = build_feature_dataframe(raw_df)
    count = upsert_features_to_hopsworks(cfg, feat_df, wait_for_job=True)
    print(f"\n--- Hopsworks Backfill Upload Complete: {count} rows materialized ---")


AGENT_CALL_LOGS_FG_NAME = "agent_call_logs_fg"
AGENT_CALL_LOGS_FG_VERSION = 1

AGENT_CALL_LOGS_COLS = [
    "call_id",
    "called_at_utc",
    "run_id",
    "city",
    "node_name",
    "provider",
    "model_name",
    "status",
    "used_fallback",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_chars",
    "response_chars",
    "error_message",
]


def build_agent_call_id(city: str, run_id: str, node_name: str) -> str:
    """Create a deterministic idempotent primary key per city/run/agent node."""
    city_slug = city.strip().lower().replace(" ", "_")
    node_slug = node_name.strip().lower().replace(" ", "_")
    return f"{city_slug}_{run_id.strip()}_{node_slug}"


def prepare_agent_call_logs_df(records_df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns and enforce strict Hopsworks-safe dtypes for agent_call_logs_fg."""
    missing = [c for c in AGENT_CALL_LOGS_COLS if c not in records_df.columns]
    if missing:
        raise ValueError(f"agent_call_logs DataFrame missing required columns: {missing}")

    df = records_df[AGENT_CALL_LOGS_COLS].copy()
    if df.empty:
        return df

    df["called_at_utc"] = pd.to_datetime(df["called_at_utc"], utc=True)

    str_cols = (
        "call_id",
        "run_id",
        "city",
        "node_name",
        "provider",
        "model_name",
        "status",
        "error_message",
    )
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)

    int_cols = (
        "used_fallback",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_chars",
        "response_chars",
    )
    for col in int_cols:
        df[col] = df[col].astype("int64")

    df["latency_ms"] = df["latency_ms"].astype("float64")

    if int(df.isna().sum().sum()) > 0:
        raise ValueError("Cannot insert NaN values into agent_call_logs_fg.")

    return df


def upsert_agent_call_logs(
    config: AppConfig,
    records_df: pd.DataFrame,
    wait_for_job: bool = True,
) -> int:
    """Create or retrieve agent_call_logs_fg and idempotently insert LLM/fallback telemetry rows."""
    prepared_df = prepare_agent_call_logs_df(records_df)
    if prepared_df.empty:
        logger.warning("Empty agent_call_logs batch; skipping Hopsworks insert.")
        return 0

    _, fs = connect_hopsworks(config)
    fg = fs.get_or_create_feature_group(
        name=AGENT_CALL_LOGS_FG_NAME,
        version=AGENT_CALL_LOGS_FG_VERSION,
        description="Telemetry ledger logging latency, token usage, status, and fallbacks for LLM agent calls.",
        primary_key=["call_id"],
        event_time="called_at_utc",
        online_enabled=False,
        time_travel_format="HUDI",
    )
    fg.insert(prepared_df, write_options={"wait_for_job": wait_for_job})
    logger.info(
        "Upserted %d row(s) into %s v%d.",
        len(prepared_df),
        AGENT_CALL_LOGS_FG_NAME,
        AGENT_CALL_LOGS_FG_VERSION,
    )
    return len(prepared_df)


def read_agent_call_logs(
    config: AppConfig,
    city: str | None = None,
) -> pd.DataFrame:
    """Read agent_call_logs_fg from Hopsworks, returning an empty typed DataFrame on cold start."""
    _, fs = connect_hopsworks(config)
    try:
        fg = fs.get_feature_group(
            name=AGENT_CALL_LOGS_FG_NAME,
            version=AGENT_CALL_LOGS_FG_VERSION,
        )
    except Exception as exc:
        err_text = str(exc).lower()
        if "404" in err_text or "not found" in err_text or "does not exist" in err_text:
            logger.info("agent_call_logs_fg not created yet; returning empty DataFrame.")
            return pd.DataFrame(columns=AGENT_CALL_LOGS_COLS)
        raise

    if fg is None:
        return pd.DataFrame(columns=AGENT_CALL_LOGS_COLS)

    df = fg.read()
    if df.empty:
        return pd.DataFrame(columns=AGENT_CALL_LOGS_COLS)

    df["called_at_utc"] = pd.to_datetime(df["called_at_utc"], utc=True)
    if city:
        df = df[df["city"] == city]

    return (
        df.sort_values(["called_at_utc", "node_name"])
        .drop_duplicates(subset=["call_id"], keep="last")
        .reset_index(drop=True)
    )

DRIFT_LOGS_FG_NAME = "drift_logs_fg"
DRIFT_LOGS_FG_VERSION = 1

DRIFT_LOGS_COLS = [
    "drift_id",
    "checked_at_utc",
    "run_id",
    "city",
    "check_type",
    "target_name",
    "status",
    "drift_detected",
    "psi_score",
    "ks_stat",
    "ks_pvalue",
    "realized_rmse",
    "ref_rmse",
    "rmse_ratio",
    "ref_sample_count",
    "curr_sample_count",
    "retrain_action",
    "retrain_triggered",
    "notes",
]


def build_drift_check_id(
    city: str,
    run_id: str,
    check_type: str,
    target_name: str,
) -> str:
    """Create a deterministic idempotent primary key per city/run/check_type/metric."""
    city_slug = city.strip().lower().replace(" ", "_")
    type_slug = check_type.strip().lower().replace(" ", "_")
    target_slug = target_name.strip().lower().replace(" ", "_")
    return f"{city_slug}_{run_id.strip()}_{type_slug}_{target_slug}"


def prepare_drift_logs_df(records_df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns and enforce strict Hopsworks-safe dtypes for drift_logs_fg."""
    missing = [c for c in DRIFT_LOGS_COLS if c not in records_df.columns]
    if missing:
        raise ValueError(f"drift_logs DataFrame missing required columns: {missing}")

    df = records_df[DRIFT_LOGS_COLS].copy()
    if df.empty:
        return df

    df["checked_at_utc"] = pd.to_datetime(df["checked_at_utc"], utc=True)

    str_cols = ("drift_id", "run_id", "city", "check_type", "target_name", "status", "retrain_action", "notes")
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)

    int_cols = ("drift_detected", "ref_sample_count", "curr_sample_count", "retrain_triggered")
    for col in int_cols:
        df[col] = df[col].astype("int64")

    float_cols = ("psi_score", "ks_stat", "ks_pvalue", "realized_rmse", "ref_rmse", "rmse_ratio")
    for col in float_cols:
        df[col] = df[col].astype("float64")
        if not np.isfinite(df[col].to_numpy()).all():
            raise ValueError(f"Non-finite float detected in drift_logs_fg column '{col}'.")

    if int(df.isna().sum().sum()) > 0:
        raise ValueError("Cannot insert NaN values into drift_logs_fg.")

    return df


def upsert_drift_logs(
    config: AppConfig,
    records_df: pd.DataFrame,
    wait_for_job: bool = True,
) -> int:
    """Create or retrieve drift_logs_fg and idempotently insert drift audit rows."""
    prepared_df = prepare_drift_logs_df(records_df)
    if prepared_df.empty:
        logger.warning("Empty drift_logs batch; skipping Hopsworks insert.")
        return 0

    _, fs = connect_hopsworks(config)
    fg = fs.get_or_create_feature_group(
        name=DRIFT_LOGS_FG_NAME,
        version=DRIFT_LOGS_FG_VERSION,
        description="Covariate (PSI/KS) and realized forecast performance drift logs plus retrain triggers.",
        primary_key=["drift_id"],
        event_time="checked_at_utc",
        online_enabled=False,
        time_travel_format="HUDI",
    )
    fg.insert(prepared_df, write_options={"wait_for_job": wait_for_job})
    logger.info(
        "Upserted %d row(s) into %s v%d.",
        len(prepared_df),
        DRIFT_LOGS_FG_NAME,
        DRIFT_LOGS_FG_VERSION,
    )
    return len(prepared_df)


def read_drift_logs(
    config: AppConfig,
    city: str | None = None,
) -> pd.DataFrame:
    """Read drift_logs_fg from Hopsworks, returning an empty typed DataFrame on cold start."""
    _, fs = connect_hopsworks(config)
    try:
        fg = fs.get_feature_group(
            name=DRIFT_LOGS_FG_NAME,
            version=DRIFT_LOGS_FG_VERSION,
        )
    except Exception as exc:
        err_text = str(exc).lower()
        if "404" in err_text or "not found" in err_text or "does not exist" in err_text:
            logger.info("drift_logs_fg not created yet; returning empty DataFrame.")
            return pd.DataFrame(columns=DRIFT_LOGS_COLS)
        raise

    if fg is None:
        return pd.DataFrame(columns=DRIFT_LOGS_COLS)

    df = fg.read()
    if df.empty:
        return pd.DataFrame(columns=DRIFT_LOGS_COLS)

    df["checked_at_utc"] = pd.to_datetime(df["checked_at_utc"], utc=True)
    if city:
        df = df[df["city"] == city]

    return (
        df.sort_values(["checked_at_utc", "check_type", "target_name"])
        .drop_duplicates(subset=["drift_id"], keep="last")
        .reset_index(drop=True)
    )
