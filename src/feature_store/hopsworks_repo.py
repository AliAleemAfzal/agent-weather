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


if __name__ == "__main__":
    cfg = load_config()
    raw_df = fetch_observations_df(cfg.database_url, cfg.city_name)
    feat_df = build_feature_dataframe(raw_df)
    count = upsert_features_to_hopsworks(cfg, feat_df, wait_for_job=True)
    print(f"\n--- Hopsworks Backfill Upload Complete: {count} rows materialized ---")