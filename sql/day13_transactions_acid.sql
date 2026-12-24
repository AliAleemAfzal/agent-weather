-- ============================================================================
-- AgentWeather SQL Curriculum — Day 13
-- Topic: PostgreSQL Transactions, ACID (BEGIN / SAVEPOINT / ROLLBACK / COMMIT)
--        + Local Forecast Ledger Mirror & Realized Error Audit Join
-- ============================================================================

-- Part A: DataLemur 'Supercloud Customer' (Microsoft - Medium)
-- (Paste your completed solution below commented out with --)


-- Part B: Local Forecast Ledger Mirror Table
CREATE TABLE IF NOT EXISTS forecast_ledger (
    ledger_id VARCHAR(160) PRIMARY KEY,
    issued_at_utc TIMESTAMPTZ NOT NULL,
    run_id VARCHAR(100) NOT NULL,
    city VARCHAR(100) NOT NULL,
    feature_timestamp_utc TIMESTAMPTZ NOT NULL,
    target_timestamp_utc TIMESTAMPTZ NOT NULL,
    horizon_hours SMALLINT NOT NULL CHECK (horizon_hours BETWEEN 1 AND 24),
    metric VARCHAR(50) NOT NULL,
    target_col VARCHAR(64) NOT NULL,
    predicted_value DOUBLE PRECISION NOT NULL,
    model_family VARCHAR(50) NOT NULL,
    model_version INTEGER NOT NULL,
    val_rmse_ref DOUBLE PRECISION NOT NULL
);

-- Part C: Hands-On ACID Transaction Drill (Atomicity + SAVEPOINT)
BEGIN;

INSERT INTO forecast_ledger (
    ledger_id, issued_at_utc, run_id, city, feature_timestamp_utc, target_timestamp_utc,
    horizon_hours, metric, target_col, predicted_value, model_family, model_version, val_rmse_ref
) VALUES (
    'lahore_2026122307_2026122407_target_temp_c_24h',
    '2026-12-23 07:00:00+00', 'tx_demo_1', 'Lahore',
    '2026-12-23 07:00:00+00', '2026-12-24 07:00:00+00',
    24, 'temp_c', 'target_temp_c_24h', 19.5, 'ridge', 1, 2.15
);

SAVEPOINT before_bad_row;

ROLLBACK;

SELECT COUNT(*) AS demo_rows_persisted
FROM forecast_ledger
WHERE run_id = 'tx_demo_1';

-- Part D: Ready-Made Query for Day 14/17 — Match Predictions vs. Realized Actuals
SELECT
    fl.city,
    fl.metric,
    COUNT(*) AS matched_forecasts,
    ROUND(AVG(ABS(obs.temp_c - fl.predicted_value))::numeric, 3) AS realized_mae_c,
    ROUND(SQRT(AVG(POWER(obs.temp_c - fl.predicted_value, 2)))::numeric, 3) AS realized_rmse_c
FROM forecast_ledger AS fl
INNER JOIN weather_observations AS obs
    ON fl.city = obs.city
   AND fl.target_timestamp_utc = obs.timestamp_utc
WHERE fl.metric = 'temp_c'
  AND fl.model_family <> 'smoke_test'
GROUP BY fl.city, fl.metric;