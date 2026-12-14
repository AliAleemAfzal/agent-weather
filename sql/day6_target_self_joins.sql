-- ============================================================================
-- AgentWeather SQL Curriculum — Day 6
-- Topic: Self-Joins (t paired with t + 24h) & SQL Baseline Error Calculation
-- ============================================================================

-- Part A: HackerRank Weather Observation Station 6–10
SELECT DISTINCT CITY FROM STATION WHERE CITY REGEXP '^[aeiouAEIOU]';

SELECT DISTINCT CITY FROM STATION WHERE CITY REGEXP '[aeiouAEIOU]$';

SELECT DISTINCT CITY FROM STATION WHERE CITY REGEXP '^[aeiouAEIOU].*[aeiouAEIOU]$';

SELECT DISTINCT CITY FROM STATION WHERE CITY NOT REGEXP '^[aeiouAEIOU]';

SELECT DISTINCT CITY FROM STATION WHERE CITY NOT REGEXP '[aeiouAEIOU]$';

-- ============================================================================
-- Part B: Real AgentWeather Self-Join & 24h Naive Baseline Audit (agentweather_db)
-- ============================================================================

-- Pairs current observation (cur) with realized observation 24 hours later (fut)
-- and computes the Naive Persistence Baseline (predicting fut.val = cur.val).
SELECT
    cur.city,
    COUNT(*) AS paired_24h_samples,
    ROUND(AVG(ABS(fut.temp_c - cur.temp_c))::numeric, 3) AS naive_temp_mae_c,
    ROUND(SQRT(AVG(POWER(fut.temp_c - cur.temp_c, 2)))::numeric, 3) AS naive_temp_rmse_c,
    ROUND(AVG(ABS(fut.aqi - cur.aqi))::numeric, 2) AS naive_aqi_mae,
    ROUND(SQRT(AVG(POWER(fut.aqi - cur.aqi, 2)))::numeric, 2) AS naive_aqi_rmse
FROM weather_observations AS cur
INNER JOIN weather_observations AS fut
    ON cur.city = fut.city
   AND fut.timestamp_utc = cur.timestamp_utc + INTERVAL '24 hours'
GROUP BY cur.city;