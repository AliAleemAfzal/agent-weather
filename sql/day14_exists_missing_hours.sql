-- ============================================================================
-- AgentWeather SQL Curriculum — Day 14
-- Topic: EXISTS Semi-Joins, NOT EXISTS Anti-Joins & generate_series() Gap Audit
-- ============================================================================

-- Part A: DataLemur 'App Click-through Rate (CTR)' (Facebook)
-- (Paste your completed solution below commented out with --)


-- Part B: Real Data-Quality & Ledger Audits on agentweather_db

-- 1. Missing-hour detector across your entire Lahore observation history
WITH bounds AS (
    SELECT
        MIN(timestamp_utc) AS min_ts,
        MAX(timestamp_utc) AS max_ts
    FROM weather_observations
    WHERE city = 'Lahore'
),
expected_hours AS (
    SELECT generate_series(min_ts, max_ts, INTERVAL '1 hour') AS hour_utc
    FROM bounds
)
SELECT
    e.hour_utc,
    e.hour_utc AT TIME ZONE 'Asia/Karachi' AS hour_pkt
FROM expected_hours AS e
WHERE NOT EXISTS (
    SELECT 1
    FROM weather_observations AS w
    WHERE w.city = 'Lahore'
      AND w.timestamp_utc = e.hour_utc
)
ORDER BY e.hour_utc DESC
LIMIT 50;

-- 2. Summarize total expected vs. present vs. missing hours
WITH bounds AS (
    SELECT
        MIN(timestamp_utc) AS min_ts,
        MAX(timestamp_utc) AS max_ts
    FROM weather_observations
    WHERE city = 'Lahore'
),
expected_hours AS (
    SELECT generate_series(min_ts, max_ts, INTERVAL '1 hour') AS hour_utc
    FROM bounds
)
SELECT
    COUNT(*) AS expected_total_hours,
    COUNT(*) FILTER (
        WHERE EXISTS (
            SELECT 1 FROM weather_observations AS w
            WHERE w.city = 'Lahore' AND w.timestamp_utc = e.hour_utc
        )
    ) AS present_hours,
    COUNT(*) FILTER (
        WHERE NOT EXISTS (
            SELECT 1 FROM weather_observations AS w
            WHERE w.city = 'Lahore' AND w.timestamp_utc = e.hour_utc
        )
    ) AS missing_hours
FROM expected_hours AS e;

-- 3. Semi-join EXISTS: local Lahore dates with AT LEAST ONE severe smog hour (AQI >= 200)
WITH local_dates AS (
    SELECT DISTINCT DATE(timestamp_utc AT TIME ZONE 'Asia/Karachi') AS date_pkt
    FROM weather_observations
    WHERE city = 'Lahore'
)
SELECT d.date_pkt
FROM local_dates AS d
WHERE EXISTS (
    SELECT 1
    FROM weather_observations AS w
    WHERE w.city = 'Lahore'
      AND DATE(w.timestamp_utc AT TIME ZONE 'Asia/Karachi') = d.date_pkt
      AND w.aqi >= 200
)
ORDER BY d.date_pkt DESC
LIMIT 20;

-- 4. Forecast-horizon completeness check on local forecast_ledger (when populated)
WITH expected_horizons AS (
    SELECT generate_series(1, 24) AS h
),
runs AS (
    SELECT DISTINCT run_id, metric
    FROM forecast_ledger
    WHERE model_family <> 'smoke_test'
)
SELECT r.run_id, r.metric, eh.h AS missing_horizon
FROM runs AS r
CROSS JOIN expected_horizons AS eh
WHERE NOT EXISTS (
    SELECT 1
    FROM forecast_ledger AS fl
    WHERE fl.run_id = r.run_id
      AND fl.metric = r.metric
      AND fl.horizon_hours = eh.h
)
ORDER BY r.run_id, r.metric, eh.h;