"""Centralized configuration loader for AgentWeather."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when required environment configuration is missing or invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings validated at startup."""

    openweather_api_key: str
    aqicn_api_token: str
    database_url: str | None
    hopsworks_api_key: str
    hopsworks_project: str
    hopsworks_host: str
    city_name: str
    city_lat: float
    city_lon: float
    aqicn_station_id: str
    openweather_base_url: str = "https://api.openweathermap.org/data/2.5"
    aqicn_base_url: str = "https://api.waqi.info"
    request_timeout_sec: int = 15
    groq_api_key: str | None = None
    groq_model: str | None = None


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your_"):
        raise ConfigError(
            f"Missing or placeholder environment variable '{name}'. "
            f"Check your .env file."
        )
    return value


def load_config(require_db: bool = True) -> AppConfig:
   
    """Load and validate configuration; set require_db=False in cloud runners."""
    load_dotenv()

    openweather_key = _require_env("OPENWEATHER_API_KEY")
    aqicn_token = _require_env("AQICN_API_KEY")

    if require_db:
        database_url = _require_env("DATABASE_URL")
    else:
        raw_db_url = os.getenv("DATABASE_URL", "").strip()
        database_url = (
            raw_db_url if raw_db_url and not raw_db_url.startswith("your_") else None
        )

    hopsworks_key = _require_env("HOPSWORKS_API_KEY")
    hopsworks_project = _require_env("HOPSWORKS_PROJECT")
    hopsworks_host = (
        os.getenv("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai").strip()
        or "eu-west.cloud.hopsworks.ai"
    )

    city_name = os.getenv("CITY_NAME", "Lahore").strip()
    aqicn_station = os.getenv("AQICN_STATION_ID", "lahore").strip()

    try:
        city_lat = float(os.getenv("CITY_LAT", "31.5204"))
        city_lon = float(os.getenv("CITY_LON", "74.3587"))
    except ValueError as exc:
        raise ConfigError("CITY_LAT and CITY_LON must be valid numbers.") from exc

    return AppConfig(
        openweather_api_key=openweather_key,
        aqicn_api_token=aqicn_token,
        database_url=database_url,
        hopsworks_api_key=hopsworks_key,
        hopsworks_project=hopsworks_project,
        hopsworks_host=hopsworks_host,
        city_name=city_name,
        city_lat=city_lat,
        city_lon=city_lon,
        aqicn_station_id=aqicn_station,
    groq_api_key=os.getenv("GROQ_API_KEY", "").strip() or None,
        groq_model=os.getenv("GROQ_MODEL", "").strip() or None,
    )