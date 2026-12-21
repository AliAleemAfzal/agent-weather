-- ============================================================================
-- AgentWeather SQL Curriculum — Day 11
-- Topic: COALESCE, NULLIF, Anti-Joins & Sparse-Sensor Data Quality Auditing
-- ============================================================================

-- Part A: HackerRank 'The Blunder' & DataLemur 'Page With No Likes'
-- (Paste your completed solutions below commented out with --)


-- ============================================================================
-- Part B: Sparse-Sensor & Null-Safe Queries on agentweather_db
-- ============================================================================

-- 1. Null-rate audit across pollutant & UV columns (COUNT(*) vs COUNT(col))
SELECT
    COUNT(*) AS total_rows,
    COUNT(*) - COUNT(pm25) AS pm25_nulls,
    ROUND(100.0 * (COUNT(*) - COUNT(pm25)) / NULLIF(COUNT(*), 0), 2) AS pm25_null_pct,
    COUNT(*) - COUNT(pm10) AS pm10_nulls,
    COUNT(*) - COUNT(o3) AS o3_nulls,
    COUNT(*) - COUNT(no2) AS no2_nulls,
    COUNT(*) - COUNT(so2) AS so2_nulls,
    COUNT(*) - COUNT(co) AS co_nulls,
    COUNT(*) - COUNT(uv_index) AS uv_nulls
FROM weather_observations;

-- 2. Safe PM2.5 / PM10 ratio using COALESCE + NULLIF (prevents division-by-zero)
SELECT
    city,
    timestamp_utc,
    COALESCE(pm25, 0.0) AS pm25_clean,
    COALESCE(pm10, 0.0) AS pm10_clean,
    ROUND(
        (COALESCE(pm25, 0.0) / NULLIF(pm10, 0.0))::numeric,
        3
    ) AS fine_to_coarse_ratio,
    CASE
        WHEN pm25 IS NULL OR pm10 IS NULL THEN 'missing_sensor_fallback'
        WHEN pm10 = 0 THEN 'zero_denominator_guarded'
        ELSE 'valid_ratio'
    END AS ratio_status
FROM weather_observations
ORDER BY timestamp_utc DESC
LIMIT 25;

-- 3. Eliminating the leading NULL produced by LAG() using COALESCE
SELECT
    timestamp_utc,
    aqi,
    COALESCE(
        LAG(aqi, 1) OVER (PARTITION BY city ORDER BY timestamp_utc),
        aqi
    ) AS prev_aqi_safe,
    ROUND(
        (aqi - COALESCE(
            LAG(aqi, 1) OVER (PARTITION BY city ORDER BY timestamp_utc),
            aqi
        ))::numeric,
        2
    ) AS aqi_delta_1h_safe
FROM weather_observations
ORDER BY timestamp_utc ASC
LIMIT 10;
