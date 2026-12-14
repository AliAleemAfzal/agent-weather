"""Unit tests verifying leak-free feature engineering and exact 24h target alignment."""

import numpy as np
import pandas as pd

from src.processing.features import (
    TARGET_COLS,
    build_feature_dataframe,
    build_training_and_inference_datasets,
)


def _make_synthetic_hourly_raw(
    hours: int = 96, start: str = "2026-10-01 00:00:00+00:00"
) -> pd.DataFrame:
    """Create a clean, deterministic hourly weather DataFrame for testing."""
    timestamps = pd.date_range(start=start, periods=hours, freq="1h", tz="UTC")
    idx = np.arange(hours, dtype=float)
    return pd.DataFrame(
        {
            "city": ["Lahore"] * hours,
            "timestamp_utc": timestamps,
            "temp_c": 25.0 + 5.0 * np.sin(2.0 * np.pi * idx / 24.0),
            "humidity_pct": 55.0 + 10.0 * np.cos(2.0 * np.pi * idx / 24.0),
            "precip_mm": np.where(idx % 20 == 0, 1.5, 0.0),
            "is_raining": np.where(idx % 20 == 0, 1, 0),
            "wind_speed_ms": 2.5 + 0.5 * np.sin(idx),
            "wind_deg": (idx * 15.0) % 360.0,
            "aqi": 120.0 + 20.0 * np.cos(2.0 * np.pi * idx / 24.0),
            "uv_index": np.maximum(0.0, 6.0 * np.sin(2.0 * np.pi * idx / 24.0)),
            "pm25": 45.0 + 10.0 * np.cos(2.0 * np.pi * idx / 24.0),
            "pm10": 80.0 + 15.0 * np.cos(2.0 * np.pi * idx / 24.0),
            "o3": 30.0 + 5.0 * np.sin(idx),
            "no2": 22.0 + 4.0 * np.cos(idx),
            "so2": 8.0 + 1.0 * np.sin(idx),
            "co": 400.0 + 25.0 * np.cos(idx),
        }
    )


def test_zero_future_leakage_in_features() -> None:
    """Mutating future rows (t >= 48) must NOT change engineered features at t < 48."""
    baseline_raw = _make_synthetic_hourly_raw(hours=72)
    mutated_raw = baseline_raw.copy()

    # Inject extreme values into the final 24 hours
    mutated_raw.loc[48:, "temp_c"] = 58.0
    mutated_raw.loc[48:, "aqi"] = 495.0
    mutated_raw.loc[48:, "precip_mm"] = 99.0

    feat_baseline = build_feature_dataframe(baseline_raw)
    feat_mutated = build_feature_dataframe(mutated_raw)

    cutoff_ts = baseline_raw.loc[47, "timestamp_utc"]
    past_base = feat_baseline[feat_baseline["timestamp_utc"] <= cutoff_ts].reset_index(drop=True)
    past_mut = feat_mutated[feat_mutated["timestamp_utc"] <= cutoff_ts].reset_index(drop=True)

    pd.testing.assert_frame_equal(past_base, past_mut)


def test_exact_24h_target_alignment_and_zero_split_overlap() -> None:
    """Training target at t must equal raw observation at t + 24h, with no overlap in inference."""
    raw_df = _make_synthetic_hourly_raw(hours=96)
    train_df, infer_df = build_training_and_inference_datasets(raw_df, inference_horizon_hours=24)

    assert len(infer_df) == 24
    assert len(train_df) > 0
    assert set(TARGET_COLS).issubset(set(train_df.columns))
    assert int(train_df[TARGET_COLS].isna().sum().sum()) == 0

    # Zero timestamp overlap between training and inference sets
    overlap = set(train_df["timestamp_utc"]).intersection(set(infer_df["timestamp_utc"]))
    assert len(overlap) == 0

    # Verify exact 24h target value match on the first training row
    first_row = train_df.iloc[0]
    expected_target_ts = first_row["timestamp_utc"] + pd.Timedelta(hours=24)
    actual_future_row = raw_df[raw_df["timestamp_utc"] == expected_target_ts].iloc[0]

    assert np.isclose(first_row["target_temp_c_24h"], actual_future_row["temp_c"])
    assert np.isclose(first_row["target_aqi_24h"], actual_future_row["aqi"])


def test_discontinuous_gap_does_not_misalign_targets() -> None:
    """A multi-day gap between backfill and live data must not pair wrong timestamps as t+24h."""
    part1 = _make_synthetic_hourly_raw(hours=40, start="2026-10-01 00:00:00+00:00")
    part2 = _make_synthetic_hourly_raw(hours=40, start="2026-10-15 00:00:00+00:00")
    combined = pd.concat([part1, part2], ignore_index=True)

    train_df, _ = build_training_and_inference_datasets(combined, inference_horizon_hours=24)

    # Every single training row must satisfy target_timestamp_utc - timestamp_utc == 24 hours
    diffs = train_df["target_timestamp_utc"] - train_df["timestamp_utc"]
    assert (diffs == pd.Timedelta(hours=24)).all()