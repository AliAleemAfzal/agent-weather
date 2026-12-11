"""Multi-source timestamp alignment, source-priority fusion, and UV fallback."""

import logging
from datetime import datetime, timezone
from typing import Any

import requests
from pydantic import BaseModel, Field

from src.config import AppConfig

logger = logging.getLogger(__name__)

OPENMETEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


class FusedObservation(BaseModel):
    """Canonical hourly record containing all 6 target metrics and pollutants."""

    city: str
    timestamp_utc: datetime
    temp_c: float = Field(ge=-60.0, le=60.0)
    humidity_pct: float = Field(ge=0.0, le=100.0)
    precip_mm: float = Field(ge=0.0, le=500.0)
    is_raining: int = Field(ge=0, le=1)
    wind_speed_ms: float = Field(ge=0.0, le=120.0)
    wind_deg: float = Field(ge=0.0, le=360.0)
    aqi: float = Field(ge=0.0, le=1000.0)
    uv_index: float = Field(ge=0.0, le=20.0)
    pm25: float | None = None
    pm10: float | None = None
    o3: float | None = None
    no2: float | None = None
    so2: float | None = None
    co: float | None = None
    data_source: str = "live_fused"


def floor_to_utc_hour(ts_value: str | datetime) -> datetime:
    """Normalize an ISO string or datetime object to the exact UTC hour boundary."""
    if isinstance(ts_value, str):
        dt = datetime.fromisoformat(ts_value)
    else:
        dt = ts_value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.replace(minute=0, second=0, microsecond=0)


def _fetch_openmeteo_uv_fallback(lat: float, lon: float) -> float:
    """Fetch current UV index from Open-Meteo (free, no key) when AQICN lacks UV data."""
    try:
        resp = requests.get(
            OPENMETEO_AQ_URL,
            params={"latitude": lat, "longitude": lon, "current": "uv_index"},
            timeout=10,
        )
        resp.raise_for_status()
        uv_val = resp.json().get("current", {}).get("uv_index")
        if uv_val is not None:
            return float(uv_val)
    except requests.exceptions.RequestException as exc:
        logger.warning("Open-Meteo UV fallback failed (%s); defaulting uv_index=0.0", exc)
    return 0.0


def _pick_first_valid(*values: float | None) -> float | None:
    """Return the first non-None numeric value according to source priority."""
    for val in values:
        if val is not None:
            return float(val)
    return None


def fuse_live_observations(
    config: AppConfig,
    weather: dict[str, Any],
    ow_pollution: dict[str, Any],
    aqicn: dict[str, Any],
) -> FusedObservation:
    """Align timestamps to UTC hour and fuse meteorology + air quality into one record."""
    aligned_hour = floor_to_utc_hour(weather["observed_at_utc"])

    uv_val = aqicn.get("uv_index")
    if uv_val is None:
        logger.info("AQICN UV index missing; querying Open-Meteo UV fallback...")
        uv_val = _fetch_openmeteo_uv_fallback(config.city_lat, config.city_lon)

    fused = FusedObservation(
        city=config.city_name,
        timestamp_utc=aligned_hour,
        temp_c=weather["temp_c"],
        humidity_pct=weather["humidity_pct"],
        precip_mm=weather["precip_mm"],
        is_raining=weather["is_raining"],
        wind_speed_ms=weather["wind_speed_ms"],
        wind_deg=weather["wind_deg"],
        aqi=aqicn["aqi"],
        uv_index=float(uv_val),
        pm25=_pick_first_valid(aqicn.get("pm25"), ow_pollution.get("pm25")),
        pm10=_pick_first_valid(aqicn.get("pm10"), ow_pollution.get("pm10")),
        o3=_pick_first_valid(aqicn.get("o3"), ow_pollution.get("o3")),
        no2=_pick_first_valid(aqicn.get("no2"), ow_pollution.get("no2")),
        so2=_pick_first_valid(aqicn.get("so2"), ow_pollution.get("so2")),
        co=_pick_first_valid(aqicn.get("co"), ow_pollution.get("co")),
        data_source="live_fused",
    )
    logger.info(
        "Fused observation for %s @ %s | Temp=%.1f°C, AQI=%.0f, UV=%.2f",
        fused.city,
        fused.timestamp_utc.isoformat(),
        fused.temp_c,
        fused.aqi,
        fused.uv_index,
    )
    return fused