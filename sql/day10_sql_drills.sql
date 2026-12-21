-- ============================================================================
-- AgentWeather SQL Curriculum — Day 10
-- Topic: Timed DataLemur Medium Drills + Multi-CTE Weekday vs. Weekend Profile
-- ============================================================================

-- Part A: DataLemur 'Tweets' Rolling Averages' (Twitter - Medium)
-- (Paste your completed solution below commented out with --)

-- Part B: DataLemur 'User's Third Transaction' (Uber - Medium)
-- (Paste your completed solution below commented out with --)


-- ============================================================================
-- Part C: Multi-CTE Lahore Weekday vs. Weekend Pollution & Climate Analysis
-- ============================================================================

WITH local_obs AS (
    SELECT
        city,
        timestamp_utc AT TIME ZONE 'Asia/Karachi' AS ts_pkt,
        temp_c,
        aqi,
        pm25,
        EXTRACT(ISODOW FROM (timestamp_utc AT TIME ZONE 'Asia/Karachi')) AS iso_dow
    FROM weather_observations
),
labeled_obs AS (
    SELECT
        city,
        DATE(ts_pkt) AS local_date,
        CASE
            WHEN iso_dow IN (6, 7) THEN 'Weekend (Sat-Sun)'
            ELSE 'Weekday (Mon-Fri)'
        END AS day_type,
        temp_c,
        aqi,
        pm25
    FROM local_obs
),
daily_peaks AS (
    SELECT
        city,
        day_type,
        local_date,
        MAX(aqi) AS daily_peak_aqi,
        MAX(temp_c) AS daily_peak_temp_c
    FROM labeled_obs
    GROUP BY city, day_type, local_date
)
SELECT
    l.city,
    l.day_type,
    COUNT(*) AS total_hours,
    ROUND(AVG(l.aqi)::numeric, 1) AS avg_aqi,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY l.aqi)::numeric, 1) AS median_aqi,
    ROUND(AVG(l.pm25)::numeric, 1) AS avg_pm25,
    ROUND(AVG(l.temp_c)::numeric, 2) AS avg_temp_c,
    ROUND(AVG(d.daily_peak_aqi)::numeric, 1) AS avg_daily_peak_aqi
FROM labeled_obs AS l
INNER JOIN daily_peaks AS d
    ON l.city = d.city
   AND l.local_date = d.local_date
   AND l.day_type = d.day_type
GROUP BY l.city, l.day_type
ORDER BY l.day_type ASC;