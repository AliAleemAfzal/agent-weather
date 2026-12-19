-- Build Day 7: CTEs (WITH) & Ranking Window Functions
-- Practice: ROW_NUMBER(), RANK(), DENSE_RANK(), and multi-step CTEs

-- 1. Top 3 worst smog (peak AQI) days per month in Lahore
WITH daily_air AS (
    SELECT
        city,
        DATE_TRUNC('month', timestamp_utc AT TIME ZONE 'UTC')::date AS month_utc,
        (timestamp_utc AT TIME ZONE 'UTC')::date AS day_utc,
        MAX(aqi) AS max_aqi,
        ROUND(AVG(pm25)::numeric, 2) AS avg_pm25,
        ROUND(AVG(wind_speed_ms)::numeric, 2) AS avg_wind_ms
    FROM weather_observations
    WHERE city = 'Lahore'
    GROUP BY city, month_utc, day_utc
),
ranked_days AS (
    SELECT
        month_utc,
        day_utc,
        max_aqi,
        avg_pm25,
        avg_wind_ms,
        DENSE_RANK() OVER (
            PARTITION BY month_utc
            ORDER BY max_aqi DESC
        ) AS monthly_smog_rank
    FROM daily_air
)
SELECT *
FROM ranked_days
WHERE monthly_smog_rank <= 3
ORDER BY month_utc, monthly_smog_rank, day_utc;


-- 2. Compare ROW_NUMBER() vs RANK() vs DENSE_RANK() on the hottest hours
WITH temp_ranked AS (
    SELECT
        timestamp_utc,
        temp_c,
        humidity_pct,
        ROW_NUMBER() OVER (ORDER BY temp_c DESC, timestamp_utc ASC) AS row_num,
        RANK() OVER (ORDER BY temp_c DESC) AS rank_with_gaps,
        DENSE_RANK() OVER (ORDER BY temp_c DESC) AS dense_rank_no_gaps
    FROM weather_observations
    WHERE city = 'Lahore'
)
SELECT *
FROM temp_ranked
WHERE row_num <= 15
ORDER BY row_num;


-- 3. Multi-CTE: Compare each month's cleanest day vs dirtiest day
WITH daily_summary AS (
    SELECT
        DATE_TRUNC('month', timestamp_utc AT TIME ZONE 'UTC')::date AS month_utc,
        (timestamp_utc AT TIME ZONE 'UTC')::date AS day_utc,
        ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
        ROUND(AVG(temp_c)::numeric, 1) AS avg_temp_c,
        ROUND(AVG(humidity_pct)::numeric, 1) AS avg_humidity_pct,
        ROUND(SUM(precip_mm)::numeric, 2) AS total_precip_mm
    FROM weather_observations
    WHERE city = 'Lahore'
    GROUP BY month_utc, day_utc
),
extremes AS (
    SELECT
        *,
        ROW_NUMBER() OVER (PARTITION BY month_utc ORDER BY avg_aqi ASC, day_utc ASC) AS clean_rn,
        ROW_NUMBER() OVER (PARTITION BY month_utc ORDER BY avg_aqi DESC, day_utc ASC) AS dirty_rn
    FROM daily_summary
)
SELECT
    month_utc,
    CASE WHEN clean_rn = 1 THEN 'Cleanest' ELSE 'Dirtiest' END AS day_type,
    day_utc,
    avg_aqi,
    avg_temp_c,
    avg_humidity_pct,
    total_precip_mm
FROM extremes
WHERE clean_rn = 1 OR dirty_rn = 1
ORDER BY month_utc, day_type;