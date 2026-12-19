"""Dual-mode live hourly incremental pipeline (PostgreSQL optional + Hopsworks Feature Store)."""

import argparse
import logging
from datetime import timezone
from typing import Any

import pandas as pd
import requests

from src.config import AppConfig, load_config
from src.db.postgres_repo import fetch_observations_df, init_schema, upsert_observation
from src.feature_store.hopsworks_repo import (
    read_features_from_hopsworks,
    upsert_features_to_hopsworks,
)
from src.ingestion.aqicn_client import fetch_aqicn_feed
from src.ingestion.openweather_client import fetch_air_pollution, fetch_current_weather
from src.ingestion.raw_storage import save_raw_payload
from src.processing.features import build_feature_dataframe
from src.processing.fusion import FusedObservation, fuse_live_observations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

RAW_OBS_COLS = [
    "city",
    "timestamp_utc",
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
]

CONTEXT_WINDOW_HOURS = 48
MAX_CONTIGUITY_GAP_HOURS = 3


def _fetch_openmeteo_json(url: str, params: dict[str, Any]) -> pd.DataFrame:
    """Fetch hourly arrays from an Open-Meteo endpoint into a UTC DataFrame."""
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError(f"Open-Meteo API error: {payload.get('reason')}")
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise RuntimeError(f"Missing 'hourly' block from {url}")
    df = pd.DataFrame(hourly)
    df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
    return df.drop(columns=["time"])


def _fetch_recent_openmeteo_context(
    config: AppConfig,
    target_hour_utc: pd.Timestamp,
) -> pd.DataFrame:
    """
    Fetch trailing 48 hours of strictly past observations (timestamp_utc < target_hour_utc)
    from Open-Meteo to bridge any backfill-to-live or outage gap without future leakage.
    """
    weather_df = _fetch_openmeteo_json(
        OPENMETEO_FORECAST_URL,
        {
            "latitude": config.city_lat,
            "longitude": config.city_lon,
            "hourly": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "wind_speed_10m,wind_direction_10m"
            ),
            "wind_speed_unit": "ms",
            "past_days": 3,
            "forecast_days": 1,
            "timezone": "UTC",
        },
    ).rename(
        columns={
            "temperature_2m": "temp_c",
            "relative_humidity_2m": "humidity_pct",
            "precipitation": "precip_mm",
            "wind_speed_10m": "wind_speed_ms",
            "wind_direction_10m": "wind_deg",
        }
    )

    aq_df = _fetch_openmeteo_json(
        OPENMETEO_AQ_URL,
        {
            "latitude": config.city_lat,
            "longitude": config.city_lon,
            "hourly": (
                "us_aqi,uv_index,pm2_5,pm10,ozone,"
                "nitrogen_dioxide,sulphur_dioxide,carbon_monoxide"
            ),
            "past_days": 3,
            "forecast_days": 1,
            "timezone": "UTC",
        },
    ).rename(
        columns={
            "us_aqi": "aqi",
            "pm2_5": "pm25",
            "ozone": "o3",
            "nitrogen_dioxide": "no2",
            "sulphur_dioxide": "so2",
            "carbon_monoxide": "co",
        }
    )

    merged = (
        pd.merge(weather_df, aq_df, on="timestamp_utc", how="inner")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    # Anti-leakage guard: drop current and future forecast hours
    merged = merged[merged["timestamp_utc"] < target_hour_utc].copy()
    if len(merged) < 24:
        raise RuntimeError(
            f"Open-Meteo returned only {len(merged)} past hours before {target_hour_utc}."
        )

    numeric_cols = [
        "temp_c",
        "humidity_pct",
        "precip_mm",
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
    ]
    merged[numeric_cols] = (
        merged[numeric_cols]
        .interpolate(method="linear", limit=3)
        .ffill()
        .bfill()
    )

    merged["temp_c"] = merged["temp_c"].clip(-60.0, 60.0)
    merged["humidity_pct"] = merged["humidity_pct"].clip(0.0, 100.0)
    merged["precip_mm"] = merged["precip_mm"].clip(lower=0.0)
    merged["wind_speed_ms"] = merged["wind_speed_ms"].clip(lower=0.0)
    merged["wind_deg"] = merged["wind_deg"].mod(360.0)
    merged["aqi"] = merged["aqi"].clip(lower=0.0)
    merged["uv_index"] = merged["uv_index"].clip(lower=0.0)
    for col in ["pm25", "pm10", "o3", "no2", "so2", "co"]:
        merged[col] = merged[col].clip(lower=0.0)

    merged["is_raining"] = (merged["precip_mm"] > 0.0).astype("int64")
    merged["city"] = config.city_name

    result = merged[RAW_OBS_COLS].tail(CONTEXT_WINDOW_HOURS).reset_index(drop=True)
    logger.info(
        "Fetched %d trailing Open-Meteo context hours (%s -> %s)",
        len(result),
        result["timestamp_utc"].min(),
        result["timestamp_utc"].max(),
    )
    return result


def _prepare_past_context(
    df: pd.DataFrame,
    target_hour_utc: pd.Timestamp,
) -> pd.DataFrame | None:
    """Return sorted, deduplicated strictly-past rows if contiguous and fresh, else None."""
    if df.empty or any(col not in df.columns for col in RAW_OBS_COLS):
        return None

    past = df.copy()
    past["timestamp_utc"] = pd.to_datetime(past["timestamp_utc"], utc=True)
    past = (
        past[past["timestamp_utc"] < target_hour_utc]
        .sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
    )
    if len(past) < 24:
        return None

    staleness = target_hour_utc - past["timestamp_utc"].max()
    if staleness > pd.Timedelta(hours=MAX_CONTIGUITY_GAP_HOURS):
        logger.info(
            "Stored context is stale by %s (> %dh limit).",
            staleness,
            MAX_CONTIGUITY_GAP_HOURS,
        )
        return None

    trailing_diffs = past.tail(24)["timestamp_utc"].diff().dropna()
    if not bool((trailing_diffs <= pd.Timedelta(hours=MAX_CONTIGUITY_GAP_HOURS)).all()):
        logger.info(
            "Stored context has a gap > %dh inside trailing 24 hours.",
            MAX_CONTIGUITY_GAP_HOURS,
        )
        return None

    return past[RAW_OBS_COLS].tail(CONTEXT_WINDOW_HOURS).reset_index(drop=True)


def _load_feature_context(
    config: AppConfig,
    target_hour_utc: pd.Timestamp,
    skip_postgres: bool,
) -> tuple[pd.DataFrame, str]:
    """Select freshest contiguous past observations: Postgres -> Hopsworks -> Open-Meteo."""
    if not skip_postgres and config.database_url:
        try:
            pg_df = fetch_observations_df(config.database_url, config.city_name)
            ctx = _prepare_past_context(pg_df, target_hour_utc)
            if ctx is not None:
                return ctx, "postgresql"
        except Exception as exc:
            logger.warning("Could not read context from PostgreSQL (%s); checking Hopsworks.", exc)

    try:
        hw_df = read_features_from_hopsworks(config, city=config.city_name)
        ctx = _prepare_past_context(hw_df, target_hour_utc)
        if ctx is not None:
            return ctx, "hopsworks"
    except Exception as exc:
        logger.warning("Could not read context from Hopsworks (%s); using Open-Meteo.", exc)

    logger.warning(
        "No fresh contiguous context found in DB/Feature Store; bridging gap via Open-Meteo past_days=3."
    )
    return _fetch_recent_openmeteo_context(config, target_hour_utc), "openmeteo_bridge"


def _fused_to_raw_df(obs: FusedObservation) -> pd.DataFrame:
    """Convert a validated FusedObservation into a 1-row DataFrame matching RAW_OBS_COLS."""
    row = {k: v for k, v in obs.model_dump().items() if k in RAW_OBS_COLS}
    df = pd.DataFrame([row])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df[RAW_OBS_COLS]


def run_hourly_incremental_pipeline(
    config: AppConfig,
    skip_postgres: bool = False,
    wait_for_job: bool = True,
) -> pd.DataFrame:
    """
    Execute one end-to-end live hourly ingestion + incremental feature upsert cycle.
    Returns the single-row engineered feature DataFrame upserted to Hopsworks.
    """
    # 1. Fetch live APIs and archive raw JSON payloads
    weather = fetch_current_weather(config)
    ow_pollution = fetch_air_pollution(config)
    aqicn = fetch_aqicn_feed(config)

    save_raw_payload("openweather_weather", weather["raw_payload"])
    save_raw_payload("openweather_pollution", ow_pollution["raw_payload"])
    save_raw_payload("aqicn", aqicn["raw_payload"])

    # 2. Fuse, align to UTC hour, and validate via Pydantic
    fused = fuse_live_observations(config, weather, ow_pollution, aqicn)
    target_hour_utc = pd.Timestamp(fused.timestamp_utc)
    if target_hour_utc.tzinfo is None:
        target_hour_utc = target_hour_utc.tz_localize(timezone.utc)
    else:
        target_hour_utc = target_hour_utc.tz_convert(timezone.utc)

    # 3. Optional local PostgreSQL write (skipped in GitHub Actions)
    if not skip_postgres and config.database_url:
        init_schema(config.database_url)
        upsert_observation(config.database_url, fused)
    else:
        logger.info("Skipping PostgreSQL write (cloud / --skip-postgres mode).")

    # 4. Load contiguous strictly-past 48h context and append live observation
    context_df, context_source = _load_feature_context(config, target_hour_utc, skip_postgres)
    live_df = _fused_to_raw_df(fused)
    combined_df = (
        pd.concat([context_df, live_df], ignore_index=True)
        .sort_values("timestamp_utc")
        .drop_duplicates(subset=["city", "timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )

    # 5. Compute leak-free features and extract the single live hour row
    all_features_df = build_feature_dataframe(combined_df)
    latest_feature_df = all_features_df[
        all_features_df["timestamp_utc"] == target_hour_utc
    ].reset_index(drop=True)

    if len(latest_feature_df) != 1:
        raise RuntimeError(
            f"Expected exactly 1 engineered feature row for {target_hour_utc}, got {len(latest_feature_df)}."
        )

    logger.info(
        "Built live feature row for %s @ %s using context_source='%s' (%d cols).",
        fused.city,
        target_hour_utc.isoformat(),
        context_source,
        latest_feature_df.shape[1],
    )

    # 6. Idempotent upsert into Hopsworks weather_features_fg
    upsert_features_to_hopsworks(config, latest_feature_df, wait_for_job=wait_for_job)
    return latest_feature_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgentWeather live hourly ingestion & feature upsert."
    )
    parser.add_argument(
        "--skip-postgres",
        action="store_true",
        help="Skip local PostgreSQL read/write (mirrors GitHub Actions execution).",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after submitting the Hopsworks insert job.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = load_config(require_db=not args.skip_postgres)
    result_df = run_hourly_incremental_pipeline(
        cfg,
        skip_postgres=args.skip_postgres,
        wait_for_job=not args.no_wait,
    )
    print("\n--- Live Incremental Feature Row Upserted ---")
    print(
        result_df[
            [
                "city",
                "timestamp_utc",
                "temp_c",
                "humidity_pct",
                "aqi",
                "uv_index",
                "temp_c_lag_24h",
                "aqi_roll_24h_mean",
            ]
        ].to_string(index=False)
    )