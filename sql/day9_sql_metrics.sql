-- ============================================================================
-- AgentWeather SQL Curriculum — Day 9
-- Topic: SQLBolt Lessons 13-14 + Validation-Slice MAE, RMSE & R² in PostgreSQL
-- ============================================================================

-- Part A: SQLBolt Lessons 13-14 & DataLemur 'Average Review Ratings'
-- (Paste your completed solutions below)


-- ============================================================================
-- Part B: Reproduce 80/20 Chronological Validation Naive Baseline in SQL
-- ============================================================================

WITH paired_24h AS (
    SELECT
        cur.city,
        cur.timestamp_utc AS feature_ts,
        fut.timestamp_utc AS target_ts,
        cur.temp_c AS pred_temp_c,
        fut.temp_c AS actual_temp_c,
        cur.aqi AS pred_aqi,
        fut.aqi AS actual_aqi,
        ROW_NUMBER() OVER (PARTITION BY cur.city ORDER BY cur.timestamp_utc) AS rn,
        COUNT(*) OVER (PARTITION BY cur.city) AS total_rows
    FROM weather_observations AS cur
    INNER JOIN weather_observations AS fut
        ON cur.city = fut.city
       AND fut.timestamp_utc = cur.timestamp_utc + INTERVAL '24 hours'
),
val_slice AS (
    SELECT *
    FROM paired_24h
    WHERE rn > FLOOR(total_rows * 0.8)
),
val_means AS (
    SELECT
        city,
        AVG(actual_temp_c) AS mean_temp_c,
        AVG(actual_aqi) AS mean_aqi
    FROM val_slice
    GROUP BY city
)
SELECT
    v.city,
    COUNT(*) AS val_samples,
    MIN(v.feature_ts) AS val_start_utc,
    MAX(v.feature_ts) AS val_end_utc,
    ROUND(AVG(ABS(v.actual_temp_c - v.pred_temp_c))::numeric, 4) AS temp_mae_c,
    ROUND(SQRT(AVG(POWER(v.actual_temp_c - v.pred_temp_c, 2)))::numeric, 4) AS temp_rmse_c,
    ROUND(
        (1.0 - SUM(POWER(v.actual_temp_c - v.pred_temp_c, 2))
         / NULLIF(SUM(POWER(v.actual_temp_c - m.mean_temp_c, 2)), 0))::numeric,
        4
    ) AS temp_r2,
    ROUND(AVG(ABS(v.actual_aqi - v.pred_aqi))::numeric, 4) AS aqi_mae,
    ROUND(SQRT(AVG(POWER(v.actual_aqi - v.pred_aqi, 2)))::numeric, 4) AS aqi_rmse,
    ROUND(
        (1.0 - SUM(POWER(v.actual_aqi - v.pred_aqi, 2))
         / NULLIF(SUM(POWER(v.actual_aqi - m.mean_aqi, 2)), 0))::numeric,
        4
    ) AS aqi_r2
FROM val_slice AS v
INNER JOIN val_means AS m
    ON v.city = m.city
GROUP BY v.city;