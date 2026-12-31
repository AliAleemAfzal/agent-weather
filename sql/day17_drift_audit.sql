-- ============================================================================
-- AgentWeather SQL Curriculum — Day 17
-- Topic: SQL-Side Covariate Drift (Z-Shift), Rolling Volatility & drift_logs DDL
-- ============================================================================

-- Part A: DataLemur 'Sending vs. Opening Snaps' (Snapchat - Medium)
-- (Paste your completed solution below commented out with --)


-- Part B: SQL Covariate Drift Audit (80% Historical Baseline vs. Last 7 Days)
WITH ranked AS (
    SELECT
        timestamp_utc,
        temp_c,
        aqi,
        pm25,
        humidity_pct,
        wind_speed_ms,
        uv_index,
        ROW_NUMBER() OVER (ORDER BY timestamp_utc) AS rn,
        COUNT(*) OVER () AS total_rows,
        MAX(timestamp_utc) OVER () AS max_ts
    FROM weather_observations
    WHERE city = 'Lahore'
),
ref_stats AS (
    SELECT
        'temp_c' AS feature, AVG(temp_c) AS ref_mean, STDDEV_SAMP(temp_c) AS ref_std,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY temp_c) AS ref_median
    FROM ranked WHERE rn <= FLOOR(total_rows * 0.8)
    UNION ALL
    SELECT
        'aqi', AVG(aqi), STDDEV_SAMP(aqi),
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY aqi)
    FROM ranked WHERE rn <= FLOOR(total_rows * 0.8)
    UNION ALL
    SELECT
        'pm25', AVG(pm25), STDDEV_SAMP(pm25),
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pm25)
    FROM ranked WHERE rn <= FLOOR(total_rows * 0.8)
    UNION ALL
    SELECT
        'humidity_pct', AVG(humidity_pct), STDDEV_SAMP(humidity_pct),
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY humidity_pct)
    FROM ranked WHERE rn <= FLOOR(total_rows * 0.8)
),
curr_stats AS (
    SELECT
        'temp_c' AS feature, AVG(temp_c) AS curr_mean,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY temp_c) AS curr_median
    FROM ranked WHERE timestamp_utc >= max_ts - INTERVAL '167 hours'
    UNION ALL
    SELECT
        'aqi', AVG(aqi),
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY aqi)
    FROM ranked WHERE timestamp_utc >= max_ts - INTERVAL '167 hours'
    UNION ALL
    SELECT
        'pm25', AVG(pm25),
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pm25)
    FROM ranked WHERE timestamp_utc >= max_ts - INTERVAL '167 hours'
    UNION ALL
    SELECT
        'humidity_pct', AVG(humidity_pct),
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY humidity_pct)
    FROM ranked WHERE timestamp_utc >= max_ts - INTERVAL '167 hours'
)
SELECT
    r.feature,
    ROUND(r.ref_mean::numeric, 2) AS ref_mean,
    ROUND(c.curr_mean::numeric, 2) AS curr_7d_mean,
    ROUND(r.ref_median::numeric, 2) AS ref_median,
    ROUND(c.curr_median::numeric, 2) AS curr_7d_median,
    ROUND(((c.curr_mean - r.ref_mean) / NULLIF(r.ref_std, 0))::numeric, 2) AS z_shift_in_std,
    CASE
        WHEN ABS((c.curr_mean - r.ref_mean) / NULLIF(r.ref_std, 0)) >= 1.0 THEN 'MAJOR_SHIFT'
        WHEN ABS((c.curr_mean - r.ref_mean) / NULLIF(r.ref_std, 0)) >= 0.5 THEN 'MODERATE_SHIFT'
        ELSE 'STABLE'
    END AS shift_flag
FROM ref_stats AS r
INNER JOIN curr_stats AS c ON r.feature = c.feature
ORDER BY ABS((c.curr_mean - r.ref_mean) / NULLIF(r.ref_std, 0)) DESC;

-- 2. Abrupt 24h Regime Jump Detector (Rolling 24h Avg AQI vs. Previous 24h Avg AQI)
WITH rolling AS (
    SELECT
        timestamp_utc AT TIME ZONE 'Asia/Karachi' AS ts_pkt,
        AVG(aqi) OVER (
            ORDER BY timestamp_utc
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        ) AS aqi_roll_24h
    FROM weather_observations
    WHERE city = 'Lahore'
),
jumps AS (
    SELECT
        ts_pkt,
        aqi_roll_24h,
        LAG(aqi_roll_24h, 24) OVER (ORDER BY ts_pkt) AS prev_day_roll_24h
    FROM rolling
)
SELECT
    ts_pkt,
    ROUND(prev_day_roll_24h::numeric, 1) AS prev_24h_aqi,
    ROUND(aqi_roll_24h::numeric, 1) AS curr_24h_aqi,
    ROUND((aqi_roll_24h - prev_day_roll_24h)::numeric, 1) AS delta_24h_aqi
FROM jumps
WHERE prev_day_roll_24h IS NOT NULL
ORDER BY ABS(aqi_roll_24h - prev_day_roll_24h) DESC
LIMIT 15;

-- Part C: Local Mirror Table for Hopsworks drift_logs_fg + Realized Perf Audit
CREATE TABLE IF NOT EXISTS drift_logs (
    drift_id VARCHAR(200) PRIMARY KEY,
    checked_at_utc TIMESTAMPTZ NOT NULL,
    run_id VARCHAR(100) NOT NULL,
    city VARCHAR(100) NOT NULL,
    check_type VARCHAR(32) NOT NULL,
    target_name VARCHAR(64) NOT NULL,
    status VARCHAR(64) NOT NULL,
    drift_detected SMALLINT NOT NULL CHECK (drift_detected IN (0, 1)),
    psi_score DOUBLE PRECISION NOT NULL,
    ks_stat DOUBLE PRECISION NOT NULL,
    ks_pvalue DOUBLE PRECISION NOT NULL,
    realized_rmse DOUBLE PRECISION NOT NULL,
    ref_rmse DOUBLE PRECISION NOT NULL,
    rmse_ratio DOUBLE PRECISION NOT NULL,
    ref_sample_count INTEGER NOT NULL,
    curr_sample_count INTEGER NOT NULL,
    retrain_action VARCHAR(80) NOT NULL,
    retrain_triggered SMALLINT NOT NULL CHECK (retrain_triggered IN (0, 1)),
    notes TEXT NOT NULL DEFAULT ''
);

-- Ready-made realized h+24 drift query (populates cleanly as soak runs mature)
SELECT
    fl.metric,
    COUNT(*) AS h24_matched,
    ROUND(SQRT(AVG(POWER(obs.aqi - fl.predicted_value, 2)))::numeric, 3) AS realized_aqi_rmse,
    ROUND(AVG(fl.val_rmse_ref)::numeric, 3) AS ref_aqi_rmse
FROM forecast_ledger AS fl
INNER JOIN weather_observations AS obs
    ON fl.city = obs.city
   AND fl.target_timestamp_utc = obs.timestamp_utc
WHERE fl.metric = 'aqi'
  AND fl.horizon_hours = 24
  AND fl.model_family <> 'smoke_test'
GROUP BY fl.metric;
