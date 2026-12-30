-- ============================================================================
-- AgentWeather SQL Curriculum — Day 15
-- Topic: STRING_AGG, ARRAY_AGG, Gaps-and-Islands Smog Episodes & Call Logs DDL
-- ============================================================================

-- Part A: DataLemur 'Pharmacy Analytics (Part 3)' (CVS Health)
-- (Paste your completed solution below commented out with --)


-- Part B: Real Alert-Rollup Queries on agentweather_db

-- 1. Daily hazard summary using STRING_AGG + ARRAY_AGG (last 20 active hazard days)
WITH hourly_flags AS (
    SELECT
        DATE(timestamp_utc AT TIME ZONE 'Asia/Karachi') AS date_pkt,
        CASE
            WHEN aqi >= 201 THEN 'Very Unhealthy AQI'
            WHEN aqi >= 151 THEN 'Unhealthy AQI'
            WHEN temp_c >= 38.0 THEN 'Severe Heat'
            WHEN temp_c <= 5.0 THEN 'Cold Low'
            WHEN precip_mm >= 2.0 THEN 'Rain'
            WHEN humidity_pct >= 90.0 AND temp_c <= 12.0 THEN 'Fog Risk'
        END AS hazard_label,
        aqi
    FROM weather_observations
    WHERE city = 'Lahore'
)
SELECT
    date_pkt,
    COUNT(*) FILTER (WHERE hazard_label IS NOT NULL) AS hazard_hours,
    MAX(aqi) AS peak_aqi,
    STRING_AGG(DISTINCT hazard_label, ', ' ORDER BY hazard_label) AS hazards_csv,
    ARRAY_AGG(DISTINCT hazard_label ORDER BY hazard_label) AS hazards_array
FROM hourly_flags
WHERE hazard_label IS NOT NULL
GROUP BY date_pkt
ORDER BY date_pkt DESC
LIMIT 20;

-- 2. Gaps-and-Islands: detect contiguous Unhealthy+ smog episodes (AQI >= 151)
WITH smog_hours AS (
    SELECT
        timestamp_utc,
        aqi,
        timestamp_utc - (ROW_NUMBER() OVER (ORDER BY timestamp_utc)) * INTERVAL '1 hour' AS island_key
    FROM weather_observations
    WHERE city = 'Lahore'
      AND aqi >= 151
)
SELECT
    MIN(timestamp_utc) AT TIME ZONE 'Asia/Karachi' AS episode_start_pkt,
    MAX(timestamp_utc) AT TIME ZONE 'Asia/Karachi' AS episode_end_pkt,
    COUNT(*) AS duration_hours,
    ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
    ROUND(MAX(aqi)::numeric, 1) AS peak_aqi
FROM smog_hours
GROUP BY island_key
HAVING COUNT(*) >= 6
ORDER BY episode_start_pkt DESC
LIMIT 15;

-- Part C: Local Telemetry Mirror Table (mirrors Hopsworks agent_call_logs_fg)
CREATE TABLE IF NOT EXISTS agent_call_logs (
    call_id VARCHAR(180) PRIMARY KEY,
    called_at_utc TIMESTAMPTZ NOT NULL,
    run_id VARCHAR(100) NOT NULL,
    city VARCHAR(100) NOT NULL,
    node_name VARCHAR(64) NOT NULL,
    provider VARCHAR(64) NOT NULL,
    model_name VARCHAR(120) NOT NULL,
    status VARCHAR(80) NOT NULL,
    used_fallback SMALLINT NOT NULL CHECK (used_fallback IN (0, 1)),
    latency_ms DOUBLE PRECISION NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    prompt_chars INTEGER NOT NULL,
    response_chars INTEGER NOT NULL,
    error_message TEXT NOT NULL DEFAULT ''
);

-- Ready-made telemetry KPI audit
SELECT
    node_name,
    COUNT(*) AS total_calls,
    ROUND(100.0 * AVG(used_fallback)::numeric, 1) AS fallback_rate_pct,
    ROUND(AVG(latency_ms)::numeric, 1) AS avg_latency_ms,
    SUM(total_tokens) AS total_tokens_used
FROM agent_call_logs
GROUP BY node_name
ORDER BY node_name;