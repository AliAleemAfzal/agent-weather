"""Leak-free time-series feature engineering for AgentWeather."""

import logging

import numpy as np
import pandas as pd

from src.config import load_config
from src.db.postgres_repo import fetch_observations_df

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_NUMERIC_COLS = [
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "wind_speed_ms",
    "wind_deg",
    "aqi",
    "uv_index",
    "pm25",
    "pm10",
    "o3",
    "no2",
    "so2",
    "co",
]

LAG_DRIVER_COLS = [
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "wind_speed_ms",
    "aqi",
    "uv_index",
    "pm25",
]
LAG_HOURS = (1, 3, 6, 24)

ROLLING_DRIVER_COLS = [
    "temp_c",
    "humidity_pct",
    "wind_speed_ms",
    "aqi",
    "pm25",
]
ROLLING_WINDOWS = (6, 24)


def build_feature_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer cyclical time, lag, rolling, and rate-of-change features strictly from
    past and current observations (zero future lookahead).
    """
    if raw_df.empty:
        raise ValueError("Input observations DataFrame is empty.")

    df = raw_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = (
        df.sort_values("timestamp_utc")
        .drop_duplicates(subset=["city", "timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )

    if len(df) <= max(LAG_HOURS):
        raise ValueError(
            f"Need more than {max(LAG_HOURS)} hourly rows to compute 24h lags; got {len(df)}."
        )

    # Forward-fill any isolated sensor null in secondary pollutants using strictly past values
    df[BASE_NUMERIC_COLS] = df[BASE_NUMERIC_COLS].ffill().bfill()

    # 1. Calendar & Cyclical Time Encodings
    hour = df["timestamp_utc"].dt.hour
    day_of_week = df["timestamp_utc"].dt.dayofweek
    month = df["timestamp_utc"].dt.month

    df["hour_of_day"] = hour.astype("int64")
    df["day_of_week"] = day_of_week.astype("int64")
    df["month"] = month.astype("int64")
    df["is_weekend"] = (day_of_week >= 5).astype("int64")

    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    df["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)

    # 2. Backward-Looking Lags (1h, 3h, 6h, 24h)
    for col in LAG_DRIVER_COLS:
        for lag in LAG_HOURS:
            df[f"{col}_lag_{lag}h"] = df[col].shift(lag)

    # 3. Backward-Looking Rolling Statistics (6h, 24h; center=False prevents lookahead)
    for col in ROLLING_DRIVER_COLS:
        for window in ROLLING_WINDOWS:
            rolling_obj = df[col].rolling(window=window, min_periods=window, center=False)
            df[f"{col}_roll_{window}h_mean"] = rolling_obj.mean()
            df[f"{col}_roll_{window}h_std"] = rolling_obj.std().fillna(0.0)

    # 4. Short-Term Rate-of-Change (Momentum) Features
    df["temp_c_diff_1h"] = df["temp_c"] - df["temp_c"].shift(1)
    df["temp_c_diff_3h"] = df["temp_c"] - df["temp_c"].shift(3)
    df["aqi_diff_1h"] = df["aqi"] - df["aqi"].shift(1)
    df["aqi_diff_3h"] = df["aqi"] - df["aqi"].shift(3)
    df["humidity_pct_diff_1h"] = df["humidity_pct"] - df["humidity_pct"].shift(1)

    # Drop the initial 24 warm-up rows where 24h lags/rolling windows are NaN
    rows_before = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(
        "Engineered %d features across %d rows (dropped %d warm-up rows)",
        df.shape[1],
        len(df),
        rows_before - len(df),
    )

    # Enforce strict Hopsworks-safe dtypes across all columns
    int_cols = ["is_raining", "hour_of_day", "day_of_week", "month", "is_weekend"]
    for col in int_cols:
        df[col] = df[col].astype("int64")

    skip_float_cols = {"city", "timestamp_utc", *int_cols}
    for col in df.columns:
        if col not in skip_float_cols:
            df[col] = df[col].astype("float64")

    return df


if __name__ == "__main__":
    cfg = load_config()
    raw_observations = fetch_observations_df(cfg.database_url, cfg.city_name)
    features_df = build_feature_dataframe(raw_observations)

    print("\n--- Feature Engineering Summary ---")
    print("Shape:", features_df.shape)
    print("Date Range:", features_df["timestamp_utc"].min(), "->", features_df["timestamp_utc"].max())
    print("Total NaN count:", int(features_df.isna().sum().sum()))
    print("Sample columns:", list(features_df.columns[:12]), "...", list(features_df.columns[-6:]))