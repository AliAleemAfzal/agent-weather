"""Leak-free time-series feature engineering and 24h target alignment for AgentWeather."""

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

TARGET_SOURCE_COLS = [
    "aqi",
    "temp_c",
    "precip_mm",
    "is_raining",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_deg",
]

TARGET_COL_MAP = {col: f"target_{col}_24h" for col in TARGET_SOURCE_COLS}
TARGET_COLS = list(TARGET_COL_MAP.values())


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


def split_features_into_train_and_inference(
    features_df: pd.DataFrame,
    inference_horizon_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pair an engineered features DataFrame with realized t + 24h targets (training_df)
    and isolate the newest 24 hourly rows without targets yet (inference_df).
    Works identically on DataFrames produced locally or read back from Hopsworks.
    """
    df = features_df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = (
        df.sort_values("timestamp_utc")
        .drop_duplicates(subset=["city", "timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )

    targets_lookup = (
        df[["city", "timestamp_utc", *TARGET_SOURCE_COLS]]
        .rename(columns=TARGET_COL_MAP)
        .copy()
    )
    targets_lookup["target_timestamp_utc"] = targets_lookup["timestamp_utc"]
    targets_lookup["feature_timestamp_utc"] = (
        targets_lookup["timestamp_utc"] - pd.Timedelta(hours=inference_horizon_hours)
    )
    targets_lookup = targets_lookup.drop(columns=["timestamp_utc"])

    merged = pd.merge(
        df,
        targets_lookup,
        left_on=["city", "timestamp_utc"],
        right_on=["city", "feature_timestamp_utc"],
        how="left",
    ).drop(columns=["feature_timestamp_utc"])

    # Training rows: every target column is present and realized
    training_df = merged.dropna(subset=TARGET_COLS).reset_index(drop=True)
    for col in TARGET_COLS:
        if col == "target_is_raining_24h":
            training_df[col] = training_df[col].astype("int64")
        else:
            training_df[col] = training_df[col].astype("float64")

    # Inference rows: newest 24 hourly feature rows (targets lie in the future)
    inference_df = df.tail(inference_horizon_hours).copy().reset_index(drop=True)
    inference_df["target_timestamp_utc"] = inference_df["timestamp_utc"] + pd.Timedelta(
        hours=inference_horizon_hours
    )

    # Ensure zero overlap between training timestamps and held-out inference rows
    inference_ts_set = set(inference_df["timestamp_utc"])
    training_df = training_df[
        ~training_df["timestamp_utc"].isin(inference_ts_set)
    ].reset_index(drop=True)

    logger.info(
        "Split datasets -> training_df: %d rows | inference_df: %d rows (%s -> %s)",
        len(training_df),
        len(inference_df),
        inference_df["target_timestamp_utc"].min(),
        inference_df["target_timestamp_utc"].max(),
    )
    return training_df, inference_df


def build_training_and_inference_datasets(
    raw_df: pd.DataFrame,
    inference_horizon_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build engineered features from raw observations and split cleanly into:
    1. training_df: rows with exact realized ground-truth targets at t + 24h.
    2. inference_df: newest 24 hourly rows (without realized targets) used to
       forecast the next 24 hourly timestamps (t_now + 1h through t_now + 24h).
    """
    features_df = build_feature_dataframe(raw_df)
    return split_features_into_train_and_inference(
        features_df,
        inference_horizon_hours=inference_horizon_hours,
    )


if __name__ == "__main__":
    cfg = load_config()
    raw_observations = fetch_observations_df(cfg.database_url, cfg.city_name)
    train_df, infer_df = build_training_and_inference_datasets(raw_observations)

    print("\n--- Training & Inference Dataset Split Summary ---")
    print("Training shape :", train_df.shape)
    print("Inference shape:", infer_df.shape)
    print("Target columns :", TARGET_COLS)
    print(
        "Forecast horizon covered by inference_df:",
        infer_df["target_timestamp_utc"].min(),
        "->",
        infer_df["target_timestamp_utc"].max(),
    )