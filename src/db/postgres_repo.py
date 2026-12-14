"""PostgreSQL repository for schema initialization, queries, and idempotent upserts."""

import logging
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from src.config import AppConfig, load_config
from src.ingestion.aqicn_client import fetch_aqicn_feed
from src.ingestion.openweather_client import fetch_air_pollution, fetch_current_weather
from src.ingestion.raw_storage import save_raw_payload
from src.processing.fusion import FusedObservation, fuse_live_observations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SCHEMA_FILE = Path("sql/01_schema.sql")

UPSERT_SQL = """
INSERT INTO weather_observations (
    city, timestamp_utc, temp_c, humidity_pct, precip_mm, is_raining,
    wind_speed_ms, wind_deg, aqi, uv_index, pm25, pm10, o3, no2, so2, co,
    data_source, ingested_at_utc
)
VALUES (
    %(city)s, %(timestamp_utc)s, %(temp_c)s, %(humidity_pct)s, %(precip_mm)s, %(is_raining)s,
    %(wind_speed_ms)s, %(wind_deg)s, %(aqi)s, %(uv_index)s, %(pm25)s, %(pm10)s,
    %(o3)s, %(no2)s, %(so2)s, %(co)s, %(data_source)s, NOW()
)
ON CONFLICT (city, timestamp_utc)
DO UPDATE SET
    temp_c = EXCLUDED.temp_c,
    humidity_pct = EXCLUDED.humidity_pct,
    precip_mm = EXCLUDED.precip_mm,
    is_raining = EXCLUDED.is_raining,
    wind_speed_ms = EXCLUDED.wind_speed_ms,
    wind_deg = EXCLUDED.wind_deg,
    aqi = EXCLUDED.aqi,
    uv_index = EXCLUDED.uv_index,
    pm25 = EXCLUDED.pm25,
    pm10 = EXCLUDED.pm10,
    o3 = EXCLUDED.o3,
    no2 = EXCLUDED.no2,
    so2 = EXCLUDED.so2,
    co = EXCLUDED.co,
    data_source = EXCLUDED.data_source,
    ingested_at_utc = NOW();
"""

BATCH_UPSERT_SQL = """
INSERT INTO weather_observations (
    city, timestamp_utc, temp_c, humidity_pct, precip_mm, is_raining,
    wind_speed_ms, wind_deg, aqi, uv_index, pm25, pm10, o3, no2, so2, co,
    data_source, ingested_at_utc
)
VALUES %s
ON CONFLICT (city, timestamp_utc)
DO UPDATE SET
    temp_c = EXCLUDED.temp_c,
    humidity_pct = EXCLUDED.humidity_pct,
    precip_mm = EXCLUDED.precip_mm,
    is_raining = EXCLUDED.is_raining,
    wind_speed_ms = EXCLUDED.wind_speed_ms,
    wind_deg = EXCLUDED.wind_deg,
    aqi = EXCLUDED.aqi,
    uv_index = EXCLUDED.uv_index,
    pm25 = EXCLUDED.pm25,
    pm10 = EXCLUDED.pm10,
    o3 = EXCLUDED.o3,
    no2 = EXCLUDED.no2,
    so2 = EXCLUDED.so2,
    co = EXCLUDED.co,
    data_source = EXCLUDED.data_source,
    ingested_at_utc = NOW();
"""


def init_schema(database_url: str, schema_path: Path = SCHEMA_FILE) -> None:
    """Execute DDL script to ensure weather_observations table and indexes exist."""
    ddl = schema_path.read_text(encoding="utf-8")
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
    logger.info("Verified PostgreSQL schema from %s", schema_path.as_posix())


def upsert_observation(database_url: str, obs: FusedObservation) -> None:
    """Idempotently insert or update a single hourly observation in PostgreSQL."""
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(UPSERT_SQL, obs.model_dump())
    logger.info(
        "Upserted observation into PostgreSQL for %s @ %s",
        obs.city,
        obs.timestamp_utc.isoformat(),
    )


def upsert_observations_batch(database_url: str, observations: list[FusedObservation]) -> int:
    """Idempotently upsert a batch of hourly observations into PostgreSQL in one transaction."""
    if not observations:
        return 0

    rows = [
        (
            obs.city,
            obs.timestamp_utc,
            obs.temp_c,
            obs.humidity_pct,
            obs.precip_mm,
            obs.is_raining,
            obs.wind_speed_ms,
            obs.wind_deg,
            obs.aqi,
            obs.uv_index,
            obs.pm25,
            obs.pm10,
            obs.o3,
            obs.no2,
            obs.so2,
            obs.co,
            obs.data_source,
        )
        for obs in observations
    ]

    template = (
        "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())"
    )
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as cur:
            execute_values(cur, BATCH_UPSERT_SQL, rows, template=template, page_size=1000)

    logger.info("Batch-upserted %d observations into PostgreSQL", len(rows))
    return len(rows)


def fetch_observations_df(database_url: str, city: str) -> pd.DataFrame:
    """Load all hourly observations for a city from PostgreSQL sorted ascending by UTC time."""
    query = """
        SELECT
            city, timestamp_utc, temp_c, humidity_pct, precip_mm, is_raining,
            wind_speed_ms, wind_deg, aqi, uv_index, pm25, pm10, o3, no2, so2, co
        FROM weather_observations
        WHERE city = %s
        ORDER BY timestamp_utc ASC;
    """
    with psycopg2.connect(database_url) as conn:
        df = pd.read_sql_query(query, conn, params=(city,))

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    logger.info("Loaded %d hourly observations for %s from PostgreSQL", len(df), city)
    return df


def run_live_ingestion_to_postgres(config: AppConfig) -> FusedObservation:
    """Fetch all live sources, archive raw payloads, fuse, and upsert to PostgreSQL."""
    init_schema(config.database_url)

    weather = fetch_current_weather(config)
    ow_pollution = fetch_air_pollution(config)
    aqicn = fetch_aqicn_feed(config)

    save_raw_payload("openweather_weather", weather["raw_payload"])
    save_raw_payload("openweather_pollution", ow_pollution["raw_payload"])
    save_raw_payload("aqicn", aqicn["raw_payload"])

    fused = fuse_live_observations(config, weather, ow_pollution, aqicn)
    upsert_observation(config.database_url, fused)
    return fused


if __name__ == "__main__":
    cfg = load_config()
    record = run_live_ingestion_to_postgres(cfg)
    print("\n--- Successfully Fused & Stored in PostgreSQL ---")
    print(record.model_dump())