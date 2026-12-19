-- ============================================================================
-- AgentWeather SQL Curriculum — Day 8
-- Topic: CASE WHEN Bucketing, Conditional Aggregation, FILTER, & NULLIF
-- ============================================================================

-- 1. US-EPA AQI Health-Tier Distribution
WITH tiered_obs AS (
    SELECT
        CASE
            WHEN aqi <= 50 THEN '1 - Good'
            WHEN aqi <= 100 THEN '2 - Moderate'
            WHEN aqi <= 150 THEN '3 - Unhealthy for Sensitive Groups'
            WHEN aqi <= 200 THEN '4 - Unhealthy'
            WHEN aqi <= 300 THEN '5 - Very Unhealthy'
            ELSE '6 - Hazardous'
        END AS aqi_tier
    FROM weather_observations
)
SELECT
    aqi_tier,
    COUNT(*) AS hour_count,
    ROUND(
        100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0),
        2
    ) AS pct_of_total_hours
FROM tiered_obs
GROUP BY aqi_tier
ORDER BY aqi_tier ASC;

-- 2. Monthly Pivot: Clean vs. Unhealthy AQI, Rainy Hours, & Extreme Heat
SELECT
    TO_CHAR(DATE_TRUNC('month', timestamp_utc), 'YYYY-MM') AS year_month,
    COUNT(*) AS total_hours,
    COUNT(*) FILTER (WHERE aqi <= 100) AS good_or_mod_hrs,
    SUM(CASE WHEN aqi > 100 AND aqi <= 150 THEN 1 ELSE 0 END) AS usg_hrs,
    SUM(CASE WHEN aqi > 150 THEN 1 ELSE 0 END) AS unhealthy_plus_hrs,
    SUM(CASE WHEN is_raining = 1 THEN 1 ELSE 0 END) AS rainy_hrs,
    SUM(CASE WHEN temp_c >= 35.0 THEN 1 ELSE 0 END) AS heat_35c_plus_hrs,
    ROUND(
        100.0 * SUM(CASE WHEN aqi > 150 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        1
    ) AS pct_unhealthy_plus
FROM weather_observations
GROUP BY DATE_TRUNC('month', timestamp_utc)
ORDER BY DATE_TRUNC('month', timestamp_utc) ASC;

-- 3. Lahore Daytime (06:00-17:59 PKT) vs. Nighttime Pollution & Temperature
SELECT
    CASE
        WHEN EXTRACT(HOUR FROM (timestamp_utc AT TIME ZONE 'Asia/Karachi')) BETWEEN 6 AND 17
            THEN 'Daytime (PKT)'
        ELSE 'Nighttime (PKT)'
    END AS period_pkt,
    COUNT(*) AS hours_observed,
    ROUND(AVG(temp_c)::numeric, 2) AS avg_temp_c,
    ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
    ROUND(AVG(uv_index)::numeric, 2) AS avg_uv_index
FROM weather_observations
GROUP BY 1
ORDER BY 1;