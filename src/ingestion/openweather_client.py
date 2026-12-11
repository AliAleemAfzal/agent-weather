from datetime import datetime, timezone
import logging
from typing import Any

import requests

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)


class OpenWeatherClientError(Exception):
    """Raised when an OpenWeather API request fails or returns unexpected data."""


def _unix_to_utc_iso(timestamp: int | float | None) -> str:
    """Convert a Unix epoch timestamp into a standardized UTC ISO-8601 string."""
    if timestamp is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()


class OpenWeatherClient:
    """Production HTTP client for OpenWeather current weather and air pollution APIs."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.session = requests.Session()

    def _fetch_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """Execute a GET request with timeout and status checks, returning parsed JSON."""
        url = f"{self.config.openweather_base_url}/{endpoint.lstrip('/')}"
        request_params = {**params, "appid": self.config.openweather_api_key}

        try:
            response = self.session.get(
                url,
                params=request_params,
                timeout=self.config.request_timeout_sec,
            )
            response.raise_for_status()
            return response.json()
        except requests.Timeout as exc:
            raise OpenWeatherClientError(
                f"OpenWeather request timed out after {self.config.request_timeout_sec}s: {url}"
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise OpenWeatherClientError(
                f"OpenWeather HTTP {status} error for {url}"
            ) from exc
        except (requests.RequestException, ValueError) as exc:
            raise OpenWeatherClientError(
                f"OpenWeather request failed for {url}: {exc}"
            ) from exc

    def fetch_current_weather(
        self, city: str, lat: float, lon: float
    ) -> dict[str, Any]:
        """Fetch and normalize current weather metrics for one city."""
        logger.info("Fetching OpenWeather current weather for %s (%.4f, %.4f)", city, lat, lon)
        payload = self._fetch_json(
            "weather",
            {"lat": lat, "lon": lon, "units": "metric"},
        )

        main_block = payload.get("main", {})
        wind_block = payload.get("wind", {})
        rain_1h = float(payload.get("rain", {}).get("1h", 0.0))
        snow_1h = float(payload.get("snow", {}).get("1h", 0.0))

        return {
            "source": "openweather",
            "city": city,
            "lat": lat,
            "lon": lon,
            "observed_at_utc": _unix_to_utc_iso(payload.get("dt")),
            "temp_c": float(main_block.get("temp", 0.0)),
            "humidity_pct": int(main_block.get("humidity", 0)),
            "precip_mm": round(rain_1h + snow_1h, 3),
            "is_raining": 1 if rain_1h > 0 else 0,
            "wind_speed_ms": float(wind_block.get("speed", 0.0)),
            "wind_deg": float(wind_block.get("deg", 0.0)),
            "raw_payload": payload,
        }

    def fetch_air_pollution(
        self, city: str, lat: float, lon: float
    ) -> dict[str, Any]:
        """Fetch and normalize current air pollutant concentrations (ug/m3) for one city."""
        logger.info("Fetching OpenWeather air pollution for %s (%.4f, %.4f)", city, lat, lon)
        payload = self._fetch_json(
            "air_pollution",
            {"lat": lat, "lon": lon},
        )

        records = payload.get("list") or []
        if not records:
            raise OpenWeatherClientError(
                f"OpenWeather air_pollution returned empty 'list' for {city}"
            )

        latest = records[0]
        components = latest.get("components", {})

        return {
            "source": "openweather",
            "city": city,
            "lat": lat,
            "lon": lon,
            "observed_at_utc": _unix_to_utc_iso(latest.get("dt")),
            "owm_aqi_index": int(latest.get("main", {}).get("aqi", 0)),
            "pm25": float(components.get("pm2_5", 0.0)),
            "pm10": float(components.get("pm10", 0.0)),
            "o3": float(components.get("o3", 0.0)),
            "no2": float(components.get("no2", 0.0)),
            "so2": float(components.get("so2", 0.0)),
            "co": float(components.get("co", 0.0)),
            "raw_payload": payload,
        }


def fetch_current_weather(config: AppConfig) -> dict[str, Any]:
    """Convenience wrapper to fetch configured city's current weather."""
    return OpenWeatherClient(config).fetch_current_weather(
        config.city_name, config.city_lat, config.city_lon
    )


def fetch_air_pollution(config: AppConfig) -> dict[str, Any]:
    """Convenience wrapper to fetch configured city's air pollution."""
    return OpenWeatherClient(config).fetch_air_pollution(
        config.city_name, config.city_lat, config.city_lon
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_config()
    client = OpenWeatherClient(cfg)
    weather = client.fetch_current_weather(cfg.city_name, cfg.city_lat, cfg.city_lon)
    pollution = client.fetch_air_pollution(cfg.city_name, cfg.city_lat, cfg.city_lon)
    print("\nNormalized Weather:", {k: v for k, v in weather.items() if k != "raw_payload"})
    print("Normalized Pollution:", {k: v for k, v in pollution.items() if k != "raw_payload"})