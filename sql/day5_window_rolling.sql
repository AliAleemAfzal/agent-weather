-- ============================================================================
-- AgentWeather SQL Curriculum — Day 5
-- Topic: Window Functions (ROWS BETWEEN Rolling Averages & LAG Rate-of-Change)
-- ============================================================================

-- Part A: HackerRank Weather Observation Station 1–5
SELECT CITY, STATE FROM STATION;

SELECT ROUND(SUM(LAT_N), 2), ROUND(SUM(LONG_W), 2) FROM STATION;

SELECT DISTINCT CITY FROM STATION WHERE ID % 2 = 0;

SELECT COUNT(CITY) - COUNT(DISTINCT CITY) FROM STATION;

(SELECT CITY, LENGTH(CITY) FROM STATION ORDER BY LENGTH(CITY) ASC, CITY ASC LIMIT 1)
UNION
(SELECT CITY, LENGTH(CITY) FROM STATION ORDER BY LENGTH(CITY) DESC, CITY ASC LIMIT 1);

-- ============================================================================
-- Part B: Real AgentWeather Window Function Queries (Run on agentweather_db)
-- ============================================================================

-- 1. 24-Hour Rolling Average Temperature & AQI (preserving every hourly row)
SELECT
    city,
    timestamp_utc,
    temp_c,
    ROUND(
        AVG(temp_c) OVER (
            PARTITION BY city
            ORDER BY timestamp_utc
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        )::numeric,
        2
    ) AS temp_c_roll_24h,
    aqi,
    ROUND(
        AVG(aqi) OVER (
            PARTITION BY city
            ORDER BY timestamp_utc
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        )::numeric,
        1
    ) AS aqi_roll_24h
FROM weather_observations
ORDER BY timestamp_utc DESC
LIMIT 72;

-- 2. Top 5 Steepest 1-Hour Temperature Drops using LAG()
WITH hourly_deltas AS (
    SELECT
        city,
        timestamp_utc,
        temp_c,
        LAG(temp_c, 1) OVER (PARTITION BY city ORDER BY timestamp_utc) AS prev_temp_c,
        ROUND((temp_c - LAG(temp_c, 1) OVER (PARTITION BY city ORDER BY timestamp_utc))::numeric, 2) AS temp_change_1h
    FROM weather_observations
)
SELECT *
FROM hourly_deltas
WHERE temp_change_1h IS NOT NULL
ORDER BY temp_change_1h ASC
LIMIT 5;