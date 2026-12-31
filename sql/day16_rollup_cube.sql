-- ============================================================================
-- AgentWeather SQL Curriculum — Day 16
-- Topic: ROLLUP, CUBE, GROUPING SETS, GROUPING() & Monthly Pivot Reporting
-- ============================================================================

-- Part A: DataLemur 'Highest-Grossing Items' (Amazon - Medium)
-- (Paste your completed solution below commented out with --)


-- Part B: Single-Pass Multi-Level Aggregations on agentweather_db

-- 1. ROLLUP: Monthly -> Daytime/Nighttime (PKT) hierarchical subtotals + Grand Total
WITH enriched AS (
    SELECT
        TO_CHAR(DATE_TRUNC('month', timestamp_utc AT TIME ZONE 'Asia/Karachi'), 'YYYY-MM') AS year_month,
        CASE
            WHEN EXTRACT(HOUR FROM (timestamp_utc AT TIME ZONE 'Asia/Karachi')) BETWEEN 6 AND 17
                THEN 'Daytime (06-17 PKT)'
            ELSE 'Nighttime (18-05 PKT)'
        END AS period_pkt,
        aqi,
        temp_c,
        pm25
    FROM weather_observations
    WHERE city = 'Lahore'
)
SELECT
    CASE WHEN GROUPING(year_month) = 1 THEN 'ALL MONTHS' ELSE year_month END AS month_label,
    CASE WHEN GROUPING(period_pkt) = 1 THEN 'ALL PERIODS' ELSE period_pkt END AS period_label,
    GROUPING(year_month) AS g_month,
    GROUPING(period_pkt) AS g_period,
    COUNT(*) AS hours_count,
    ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
    ROUND(AVG(pm25)::numeric, 1) AS avg_pm25,
    ROUND(AVG(temp_c)::numeric, 2) AS avg_temp_c
FROM enriched
GROUP BY ROLLUP (year_month, period_pkt)
ORDER BY GROUPING(year_month), year_month, GROUPING(period_pkt), period_pkt;

-- 2. CUBE: All intersections of (Day/Night PKT) x (Weekday/Weekend) + marginal totals
WITH enriched AS (
    SELECT
        CASE
            WHEN EXTRACT(HOUR FROM (timestamp_utc AT TIME ZONE 'Asia/Karachi')) BETWEEN 6 AND 17
                THEN 'Daytime'
            ELSE 'Nighttime'
        END AS period_pkt,
        CASE
            WHEN EXTRACT(ISODOW FROM (timestamp_utc AT TIME ZONE 'Asia/Karachi')) IN (6, 7)
                THEN 'Weekend'
            ELSE 'Weekday'
        END AS day_type,
        aqi,
        temp_c,
        is_raining
    FROM weather_observations
    WHERE city = 'Lahore'
)
SELECT
    CASE WHEN GROUPING(period_pkt) = 1 THEN 'ALL' ELSE period_pkt END AS period_label,
    CASE WHEN GROUPING(day_type) = 1 THEN 'ALL' ELSE day_type END AS day_type_label,
    COUNT(*) AS hours_count,
    ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
    ROUND(AVG(temp_c)::numeric, 2) AS avg_temp_c,
    SUM(is_raining) AS rainy_hours
FROM enriched
GROUP BY CUBE (period_pkt, day_type)
ORDER BY GROUPING(period_pkt), period_pkt, GROUPING(day_type), day_type;

-- 3. GROUPING SETS: Custom dashboard summary in ONE table scan (no UNION ALL!)
WITH enriched AS (
    SELECT
        CASE
            WHEN aqi <= 50 THEN '1-Good'
            WHEN aqi <= 100 THEN '2-Moderate'
            WHEN aqi <= 150 THEN '3-USG'
            WHEN aqi <= 200 THEN '4-Unhealthy'
            WHEN aqi <= 300 THEN '5-Very Unhealthy'
            ELSE '6-Hazardous'
        END AS aqi_tier,
        CASE
            WHEN EXTRACT(HOUR FROM (timestamp_utc AT TIME ZONE 'Asia/Karachi')) BETWEEN 6 AND 17
                THEN 'Daytime'
            ELSE 'Nighttime'
        END AS period_pkt,
        aqi
    FROM weather_observations
    WHERE city = 'Lahore'
)
SELECT
    CASE
        WHEN GROUPING(aqi_tier) = 0 THEN 'By AQI Tier'
        WHEN GROUPING(period_pkt) = 0 THEN 'By Period'
        ELSE 'Grand Total'
    END AS slice_type,
    COALESCE(aqi_tier, '-') AS aqi_tier,
    COALESCE(period_pkt, '-') AS period_pkt,
    COUNT(*) AS hours_count,
    ROUND(AVG(aqi)::numeric, 1) AS avg_aqi
FROM enriched
GROUP BY GROUPING SETS ((aqi_tier), (period_pkt), ())
ORDER BY slice_type, aqi_tier, period_pkt;
