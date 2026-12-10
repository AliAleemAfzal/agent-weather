from dataclasses import dataclass
import os
from dotenv import load_dotenv


def _get_required_env(name: str) -> str:
    """Read an environment variable and fail fast if missing or still a placeholder."""
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your_"):
        raise EnvironmentError(
            f"Missing or unconfigured environment variable '{name}'."
        )
    return value


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings loaded once at startup."""

    openweather_api_key: str
    aqicn_api_key: str
    database_url: str
    city_name: str = "Lahore"
    city_lat: float = 31.5204
    city_lon: float = 74.3587
    openweather_base_url: str = "https://api.openweathermap.org/data/2.5"
    request_timeout_sec: int = 10


def load_config() -> AppConfig:
    """Load .env values and return a validated, read-only AppConfig object."""
    load_dotenv()

    return AppConfig(
        openweather_api_key=_get_required_env("OPENWEATHER_API_KEY"),
        aqicn_api_key=_get_required_env("AQICN_API_KEY"),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/agentweather_db",
        ).strip(),
        city_name=os.getenv("CITY_NAME", "Lahore").strip(),
        city_lat=float(os.getenv("CITY_LAT", "31.5204")),
        city_lon=float(os.getenv("CITY_LON", "74.3587")),
    )