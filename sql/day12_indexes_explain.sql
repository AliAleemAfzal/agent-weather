-- ============================================================================
-- AgentWeather SQL Curriculum — Day 12
-- Topic: Query Plans, EXPLAIN (ANALYZE, BUFFERS), & Partial Indexes
-- ============================================================================

-- Part A: DataLemur 'Second Day Confirmation' (TikTok)
-- (Paste your completed solution below commented out with --)

-- 1. List existing indexes on weather_observations
SELECT indexname, indexdef
FROM pg_indexes
WHERE tablename = 'weather_observations'
ORDER BY indexname;

-- 2. Baseline plan: recent 30-day range query
EXPLAIN (ANALYZE, BUFFERS)
SELECT timestamp_utc, temp_c, aqi, uv_index
FROM weather_observations
WHERE city = 'Lahore'
  AND timestamp_utc >= NOW() - INTERVAL '30 days'
ORDER BY timestamp_utc DESC;

-- 3. Alert-threshold query BEFORE partial index
EXPLAIN (ANALYZE, BUFFERS)
SELECT timestamp_utc, aqi, pm25
FROM weather_observations
WHERE city = 'Lahore'
  AND aqi >= 250
ORDER BY timestamp_utc DESC;

-- 4. Create compact partial index targeting ONLY extreme smog hours (aqi >= 250)
CREATE INDEX IF NOT EXISTS idx_weather_extreme_aqi
    ON weather_observations (city, timestamp_utc DESC)
    WHERE aqi >= 250;

ANALYZE weather_observations;

-- 5. Re-run AFTER partial index and compare scan type + buffers
EXPLAIN (ANALYZE, BUFFERS)
SELECT timestamp_utc, aqi, pm25
FROM weather_observations
WHERE city = 'Lahore'
  AND aqi >= 250
ORDER BY timestamp_utc DESC;
