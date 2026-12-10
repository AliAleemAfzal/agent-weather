"""Pydantic validation schemas (data contracts) for raw and fused weather records."""

from datetime import datetime
from pydantic import BaseModel, Field


class OpenWeatherWeatherSchema(BaseModel):
    """Contract for normalized OpenWeather current meteorology readings."""

    source: str
    city: str
    observed_at_utc: datetime
    temp_c: float = Field(ge=-60.0, le=60.0)
    humidity_pct: float = Field(ge=0.0, le=100.0)
    precip_mm: float = Field(ge=0.0, le=500.0)
    is_raining: int = Field(ge=0, le=1)
    wind_speed_ms: float = Field(ge=0.0, le=120.0)
    wind_deg: float = Field(ge=0.0, le=360.0)


class OpenWeatherPollutionSchema(BaseModel):
    """Contract for normalized OpenWeather air pollution readings."""

    source: str
    city: str
    observed_at_utc: datetime
    owm_aqi_index: int = Field(ge=0, le=5)
    pm25: float = Field(ge=0.0, le=2000.0)
    pm10: float = Field(ge=0.0, le=3000.0)
    o3: float = Field(ge=0.0, le=2000.0)
    no2: float = Field(ge=0.0, le=2000.0)
    so2: float = Field(ge=0.0, le=2000.0)
    co: float = Field(ge=0.0, le=50000.0)


class AQICNSchema(BaseModel):
    """Contract for normalized AQICN station feed readings."""

    source: str
    city: str
    station_name: str
    observed_at_utc: datetime
    aqi: float = Field(ge=0.0, le=1000.0)
    pm25: float | None = Field(default=None, ge=0.0, le=2000.0)
    pm10: float | None = Field(default=None, ge=0.0, le=3000.0)
    o3: float | None = Field(default=None, ge=0.0, le=2000.0)
    no2: float | None = Field(default=None, ge=0.0, le=2000.0)
    so2: float | None = Field(default=None, ge=0.0, le=2000.0)
    co: float | None = Field(default=None, ge=0.0, le=50000.0)
    uv_index: float | None = Field(default=None, ge=0.0, le=20.0)