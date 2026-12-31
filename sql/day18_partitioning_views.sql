-- ============================================================================
-- AgentWeather SQL Curriculum - Day 18
-- Topic: Production BI Views, Declarative Range Partitioning & Retention Audit
-- ============================================================================

-- Part A: DataLemur 'Active User Retention' (Facebook - Hard)
-- (Paste your completed solution below commented out with --)


-- ============================================================================
-- Part B: Production Daily Completeness View (Rolling 7-Day Window)
-- ============================================================================
CREATE OR REPLACE VIEW v_daily_weather_kpi AS
WITH daily_pkt AS (
    SELECT
        city,
        DATE(timestamp_utc AT TIME ZONE 'Asia/Karachi') AS date_pkt,
        COUNT(*) AS hours_observed,
        ROUND((100.0 * COUNT(*) / 24.0)::numeric, 1) AS completeness_pct,
        ROUND(AVG(temp_c)::numeric, 2) AS avg_temp_c,
        ROUND(MIN(temp_c)::numeric, 2) AS min_temp_c,
        ROUND(MAX(temp_c)::numeric, 2) AS max_temp_c,
        ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
        ROUND(MAX(aqi)::numeric, 1) AS max_aqi,
        ROUND(AVG(pm25)::numeric, 1) AS avg_pm25,
        SUM(is_raining) AS rainy_hours
    FROM weather_observations
    GROUP BY city, DATE(timestamp_utc AT TIME ZONE 'Asia/Karachi')
)
SELECT
    city,
    date_pkt,
    hours_observed,
    completeness_pct,
    avg_temp_c,
    min_temp_c,
    max_temp_c,
    avg_aqi,
    max_aqi,
    avg_pm25,
    rainy_hours,
    ROUND(
        AVG(avg_aqi) OVER (
            PARTITION BY city
            ORDER BY date_pkt
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        )::numeric,
        1
    ) AS aqi_roll_7d_avg
FROM daily_pkt;

SELECT *
FROM v_daily_weather_kpi
WHERE city = 'Lahore'
ORDER BY date_pkt DESC
LIMIT 14;


-- ============================================================================
-- Part C: Non-Destructive Monthly Range Partitioning (Shadow Table + Pruning)
-- ============================================================================
CREATE TABLE IF NOT EXISTS weather_observations_part (
    city VARCHAR(100) NOT NULL,
    timestamp_utc TIMESTAMPTZ NOT NULL,
    temp_c DOUBLE PRECISION,
    humidity_pct DOUBLE PRECISION,
    precip_mm DOUBLE PRECISION,
    is_raining SMALLINT,
    uv_index DOUBLE PRECISION,
    wind_speed_ms DOUBLE PRECISION,
    wind_deg DOUBLE PRECISION,
    aqi DOUBLE PRECISION,
    pm25 DOUBLE PRECISION,
    PRIMARY KEY (city, timestamp_utc)
) PARTITION BY RANGE (timestamp_utc);

CREATE TABLE IF NOT EXISTS weather_observations_part_2026_11
    PARTITION OF weather_observations_part
    FOR VALUES FROM ('2026-11-01 00:00:00+00') TO ('2026-12-01 00:00:00+00');

CREATE TABLE IF NOT EXISTS weather_observations_part_2026_12
    PARTITION OF weather_observations_part
    FOR VALUES FROM ('2026-12-01 00:00:00+00') TO ('2027-01-01 00:00:00+00');

CREATE TABLE IF NOT EXISTS weather_observations_part_2027_01
    PARTITION OF weather_observations_part
    FOR VALUES FROM ('2027-01-01 00:00:00+00') TO ('2027-02-01 00:00:00+00');

CREATE TABLE IF NOT EXISTS weather_observations_part_default
    PARTITION OF weather_observations_part DEFAULT;

INSERT INTO weather_observations_part (
    city, timestamp_utc, temp_c, humidity_pct, precip_mm,
    is_raining, uv_index, wind_speed_ms, wind_deg, aqi, pm25
)
SELECT
    city, timestamp_utc, temp_c, humidity_pct, precip_mm,
    is_raining, uv_index, wind_speed_ms, wind_deg, aqi, pm25
FROM weather_observations
ON CONFLICT (city, timestamp_utc) DO NOTHING;

EXPLAIN ANALYZE
SELECT COUNT(*), ROUND(AVG(aqi)::numeric, 1) AS avg_dec_aqi
FROM weather_observations_part
WHERE city = 'Lahore'
  AND timestamp_utc >= '2026-12-01 00:00:00+00'
  AND timestamp_utc < '2027-01-01 00:00:00+00';


-- ============================================================================
-- Part D: Storage & Retention Policy Audit (1 Row per Month)
-- ============================================================================
SELECT
    table_name,
    pg_size_pretty(pg_total_relation_size(quote_ident(table_name))) AS total_size
FROM information_schema.tables
WHERE table_schema = 'public'
  AND table_name LIKE 'weather_observations%'
ORDER BY pg_total_relation_size(quote_ident(table_name)) DESC;

SELECT
    DATE_TRUNC('month', timestamp_utc AT TIME ZONE 'UTC') AS month_utc,
    COUNT(*) AS rows_in_month,
    CASE
        WHEN DATE_TRUNC('month', timestamp_utc AT TIME ZONE 'UTC')
             < DATE_TRUNC('month', NOW() AT TIME ZONE 'UTC') - INTERVAL '6 months'
            THEN 'ARCHIVE_CANDIDATE'
        ELSE 'HOT_WINDOW'
    END AS retention_tier
FROM weather_observations_part
GROUP BY 1, 3
ORDER BY 1 DESC;
