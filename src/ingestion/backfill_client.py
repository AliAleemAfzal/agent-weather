"""Historical backfill pipeline (6-12 months) via Open-Meteo Archive & Air Quality APIs."""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from src.config import AppConfig, load_config
from src.db.postgres_repo import init_schema, upsert_observations_batch
from src.processing.fusion import FusedObservation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
DEFAULT_BACKFILL_DAYS = 270  # ~9 months (satisfies mandatory 6-12 month requirement)
MAX_INTERPOLATION_HOURS = 3


class BackfillError(Exception):
    """Raised when historical backfill retrieval or validation fails."""


def _fetch_openmeteo_hourly(url: str, params: dict[str, Any]) -> pd.DataFrame:
    """Fetch hourly payload from an Open-Meteo endpoint and return a UTC-indexed DataFrame."""
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.RequestException as exc:
        raise BackfillError(f"Failed calling {url}: {exc}") from exc

    if payload.get("error"):
        raise BackfillError(f"Open-Meteo API error: {payload.get('reason')}")

    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise BackfillError(f"Missing 'hourly' block in response from {url}")

    df = pd.DataFrame(hourly)
    df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
    return df.drop(columns=["time"])


def fetch_historical_dataframe(
    config: AppConfig,
    days: int = DEFAULT_BACKFILL_DAYS,
) -> pd.DataFrame:
    """Fetch, merge, unit-align, and impute 9 months of hourly weather and air-quality history."""
    if not (180 <= days <= 365):
        raise ValueError("Backfill window must be between 180 days (6m) and 365 days (12m).")

    # End 6 days ago to avoid ERA5 reanalysis trailing lag nulls
    end_date = (datetime.now(timezone.utc) - timedelta(days=6)).date()
    start_date = end_date - timedelta(days=days)
    logger.info(
        "Fetching %d-day historical backfill for %s (%s to %s)...",
        days,
        config.city_name,
        start_date.isoformat(),
        end_date.isoformat(),
    )

    weather_df = _fetch_openmeteo_hourly(
        OPENMETEO_ARCHIVE_URL,
        {
            "latitude": config.city_lat,
            "longitude": config.city_lon,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "ms",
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

    aq_df = _fetch_openmeteo_hourly(
        OPENMETEO_AQ_URL,
        {
            "latitude": config.city_lat,
            "longitude": config.city_lon,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": "us_aqi,uv_index,pm2_5,pm10,ozone,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide",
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

    merged = pd.merge(weather_df, aq_df, on="timestamp_utc", how="inner").sort_values("timestamp_utc")

    # Reindex onto a complete hourly UTC grid so any missing API hours become explicit NaNs
    full_grid = pd.date_range(
        start=merged["timestamp_utc"].min(),
        end=merged["timestamp_utc"].max(),
        freq="1h",
        tz="UTC",
    )
    merged = merged.set_index("timestamp_utc").reindex(full_grid)
    merged.index.name = "timestamp_utc"

    numeric_cols = [
        "temp_c", "humidity_pct", "precip_mm", "wind_speed_ms", "wind_deg",
        "aqi", "uv_index", "pm25", "pm10", "o3", "no2", "so2", "co",
    ]
    missing_before = int(merged[numeric_cols].isna().sum().sum())

    # Documented imputation strategy:
    # 1) Linear interpolation for short sensor/reanalysis gaps <= 3 hours
    # 2) Forward-fill then backward-fill for any remaining boundary gaps
    merged[numeric_cols] = (
        merged[numeric_cols]
        .interpolate(method="linear", limit=MAX_INTERPOLATION_HOURS)
        .ffill()
        .bfill()
    )

    # Enforce physical bounds after floating-point interpolation
    merged["temp_c"] = merged["temp_c"].clip(-60.0, 60.0)
    merged["humidity_pct"] = merged["humidity_pct"].clip(0.0, 100.0)
    merged["precip_mm"] = merged["precip_mm"].clip(lower=0.0)
    merged["wind_speed_ms"] = merged["wind_speed_ms"].clip(lower=0.0)
    merged["wind_deg"] = merged["wind_deg"].mod(360.0)
    merged["aqi"] = merged["aqi"].clip(lower=0.0)
    merged["uv_index"] = merged["uv_index"].clip(lower=0.0)
    for col in ["pm25", "pm10", "o3", "no2", "so2", "co"]:
        merged[col] = merged[col].clip(lower=0.0)

    merged["is_raining"] = (merged["precip_mm"] > 0.0).astype(int)
    merged["city"] = config.city_name
    merged["data_source"] = "openmeteo_backfill"

    missing_after = int(merged[numeric_cols].isna().sum().sum())
    logger.info(
        "Imputation summary: %d missing cells before -> %d missing cells after (%d hourly rows)",
        missing_before,
        missing_after,
        len(merged),
    )
    return merged.reset_index()


def run_historical_backfill(config: AppConfig, days: int = DEFAULT_BACKFILL_DAYS) -> int:
    """Execute end-to-end historical backfill and store validated records in PostgreSQL."""
    init_schema(config.database_url)
    df = fetch_historical_dataframe(config, days=days)

    observations = [
        FusedObservation(**row)
        for row in df.to_dict(orient="records")
    ]
    inserted = upsert_observations_batch(config.database_url, observations)
    logger.info("Historical backfill complete: %d hourly records stored.", inserted)
    return inserted


if __name__ == "__main__":
    cfg = load_config()
    total = run_historical_backfill(cfg, days=DEFAULT_BACKFILL_DAYS)
    print(f"\n--- Backfill Complete: {total} hourly rows loaded into PostgreSQL ---")