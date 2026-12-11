-- ============================================================================
-- AgentWeather SQL Curriculum — Day 3
-- Source: SQLBolt Lessons 7–9 (OUTER JOIN, IS NULL, Expressions) + Live Verification
-- ============================================================================

-- Lesson 7: OUTER JOIN
SELECT DISTINCT building FROM employees;

SELECT * FROM buildings;

SELECT DISTINCT building_name, role
FROM buildings
LEFT JOIN employees ON buildings.building_name = employees.building;

-- Lesson 8: Working with NULLs (IS NULL / IS NOT NULL)
SELECT name, role FROM employees WHERE building IS NULL;

SELECT building_name
FROM buildings
LEFT JOIN employees ON buildings.building_name = employees.building
WHERE employees.name IS NULL;

-- Lesson 9: Queries with expressions & aliases
SELECT title, (domestic_sales + international_sales) / 1000000 AS gross_sales_millions
FROM movies
INNER JOIN boxoffice ON movies.id = boxoffice.movie_id;

SELECT title, rating * 10 AS rating_percent
FROM movies
INNER JOIN boxoffice ON movies.id = boxoffice.movie_id;

SELECT title, year FROM movies WHERE year % 2 = 0;

-- ============================================================================
-- Live AgentWeather Verification Queries (agentweather_db)
-- ============================================================================

-- 1. Inspect stored fused observations with computed temp_f
SELECT
    city,
    timestamp_utc,
    temp_c,
    ROUND((temp_c * 9.0 / 5.0 + 32.0)::numeric, 1) AS temp_f,
    humidity_pct,
    precip_mm,
    uv_index,
    aqi,
    pm25,
    data_source
FROM weather_observations
ORDER BY timestamp_utc DESC;

-- 2. Duplicate check (must ALWAYS return 0 rows due to composite PRIMARY KEY)
SELECT city, timestamp_utc, COUNT(*) AS row_count
FROM weather_observations
GROUP BY city, timestamp_utc
HAVING COUNT(*) > 1;