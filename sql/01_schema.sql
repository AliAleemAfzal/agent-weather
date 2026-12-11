-- ============================================================================
-- AgentWeather PostgreSQL Schema (01_schema.sql)
-- Stores aligned, validated, hourly fused weather and air quality records.
-- ============================================================================

CREATE TABLE IF NOT EXISTS weather_observations (
    city VARCHAR(100) NOT NULL,
    timestamp_utc TIMESTAMPTZ NOT NULL,
    temp_c DOUBLE PRECISION NOT NULL CHECK (temp_c BETWEEN -60.0 AND 60.0),
    humidity_pct DOUBLE PRECISION NOT NULL CHECK (humidity_pct BETWEEN 0.0 AND 100.0),
    precip_mm DOUBLE PRECISION NOT NULL CHECK (precip_mm >= 0.0),
    is_raining SMALLINT NOT NULL CHECK (is_raining IN (0, 1)),
    wind_speed_ms DOUBLE PRECISION NOT NULL CHECK (wind_speed_ms >= 0.0),
    wind_deg DOUBLE PRECISION NOT NULL CHECK (wind_deg BETWEEN 0.0 AND 360.0),
    aqi DOUBLE PRECISION NOT NULL CHECK (aqi >= 0.0),
    uv_index DOUBLE PRECISION NOT NULL CHECK (uv_index >= 0.0),
    pm25 DOUBLE PRECISION,
    pm10 DOUBLE PRECISION,
    o3 DOUBLE PRECISION,
    no2 DOUBLE PRECISION,
    so2 DOUBLE PRECISION,
    co DOUBLE PRECISION,
    data_source VARCHAR(64) NOT NULL DEFAULT 'live_fused',
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (city, timestamp_utc)
);

CREATE INDEX IF NOT EXISTS idx_weather_obs_ts
    ON weather_observations (timestamp_utc DESC);