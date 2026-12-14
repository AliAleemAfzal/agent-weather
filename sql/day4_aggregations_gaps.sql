-- ============================================================================
-- AgentWeather SQL Curriculum — Day 4
-- Source: SQLBolt Lessons 10–12 + Monthly Aggregations & Timestamp Gap Detection
-- ============================================================================

-- Lesson 10: Queries with aggregates (GROUP BY)
SELECT MAX(years_employed) AS max_years FROM employees;

SELECT role, AVG(years_employed) AS avg_years
FROM employees
GROUP BY role;

SELECT building, SUM(years_employed) AS total_years
FROM employees
GROUP BY building;

-- Lesson 11: Filtering grouped data with HAVING
SELECT role, COUNT(*) AS artist_count
FROM employees
WHERE role = 'Artist';

SELECT role, COUNT(*) AS employee_count
FROM employees
GROUP BY role;

SELECT role, SUM(years_employed) AS total_engineer_years
FROM employees
GROUP BY role
HAVING role = 'Engineer';

-- Lesson 12: Query execution order review
SELECT director, COUNT(id) AS movie_count
FROM movies
GROUP BY director;

SELECT director, SUM(domestic_sales + international_sales) AS total_sales
FROM movies
INNER JOIN boxoffice ON movies.id = boxoffice.movie_id
GROUP BY director;

-- ============================================================================
-- Real AgentWeather Analytical Queries (9-Month Dataset in agentweather_db)
-- ============================================================================

-- 1. Monthly climate & air-quality summary using DATE_TRUNC
SELECT
    DATE_TRUNC('month', timestamp_utc) AS month_utc,
    COUNT(*) AS total_hours,
    ROUND(AVG(temp_c)::numeric, 2) AS avg_temp_c,
    ROUND(MAX(temp_c)::numeric, 2) AS max_temp_c,
    ROUND(AVG(aqi)::numeric, 1) AS avg_aqi,
    ROUND(MAX(aqi)::numeric, 1) AS peak_aqi,
    ROUND(SUM(precip_mm)::numeric, 1) AS total_precip_mm
FROM weather_observations
GROUP BY DATE_TRUNC('month', timestamp_utc)
ORDER BY month_utc ASC;

-- 2. Timestamp Gap Detection using LAG() window function
-- Identifies any gap > 1 hour between consecutive rows (the only expected gap is
-- between the end of the historical backfill window and your Day 3 live row)
WITH ordered_hours AS (
    SELECT
        city,
        timestamp_utc,
        LAG(timestamp_utc) OVER (PARTITION BY city ORDER BY timestamp_utc) AS prev_timestamp_utc
    FROM weather_observations
)
SELECT
    city,
    prev_timestamp_utc,
    timestamp_utc,
    EXTRACT(EPOCH FROM (timestamp_utc - prev_timestamp_utc)) / 3600.0 AS gap_hours
FROM ordered_hours
WHERE prev_timestamp_utc IS NOT NULL
  AND timestamp_utc - prev_timestamp_utc > INTERVAL '1 hour'
ORDER BY timestamp_utc;