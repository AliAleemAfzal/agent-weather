"""AQICN (WAQI) API client for real-time station AQI, pollutants, and UV index."""

import logging
from datetime import datetime, timezone
from typing import Any

import requests

from src.config import AppConfig, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

AQICN_BASE_URL = "https://api.waqi.info/feed"
DEFAULT_TIMEOUT_SECONDS = 10


class AQICNClientError(Exception):
    """Raised when an AQICN API request or payload validation fails."""


def _parse_numeric(value: Any) -> float | None:
    """Safely convert AQICN sensor values (which can be '-', None, int, or float) to float."""
    if value is None or value == "-" or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_iaqi(iaqi_block: dict[str, Any], key: str) -> float | None:
    """Extract nested {'v': number} reading from AQICN's iaqi dictionary."""
    metric_obj = iaqi_block.get(key)
    if not isinstance(metric_obj, dict):
        return None
    return _parse_numeric(metric_obj.get("v"))


def fetch_aqicn_feed(config: AppConfig) -> dict[str, Any]:
    """Fetch real-time AQI and sub-pollutants for configured coordinates."""
    url = f"{AQICN_BASE_URL}/geo:{config.city_lat};{config.city_lon}/"
    try:
        response = requests.get(
            url,
           params={"token": config.aqicn_api_token},
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.Timeout as exc:
        logger.error("AQICN request timed out after %ss", DEFAULT_TIMEOUT_SECONDS)
        raise AQICNClientError("Timeout calling AQICN feed") from exc
    except requests.exceptions.RequestException as exc:
        logger.error("Network/HTTP error calling AQICN: %s", exc)
        raise AQICNClientError(f"Error calling AQICN feed: {exc}") from exc

    if payload.get("status") != "ok":
        error_msg = payload.get("data", "Unknown AQICN error")
        logger.error("AQICN returned non-ok status: %s", error_msg)
        raise AQICNClientError(f"AQICN API error: {error_msg}")

    data = payload.get("data", {})
    iaqi = data.get("iaqi", {})
    time_block = data.get("time", {})

    unix_ts = _parse_numeric(time_block.get("v"))
    if unix_ts is not None:
        observed_at_utc = datetime.fromtimestamp(unix_ts, tz=timezone.utc).isoformat()
    else:
        observed_at_utc = datetime.now(timezone.utc).isoformat()

    aqi_val = _parse_numeric(data.get("aqi"))
    if aqi_val is None:
        raise AQICNClientError("AQICN station returned missing/'-' overall AQI")

    result = {
        "source": "aqicn",
        "city": config.city_name,
        "station_name": data.get("city", {}).get("name", "unknown"),
        "observed_at_utc": observed_at_utc,
        "aqi": aqi_val,
        "pm25": _extract_iaqi(iaqi, "pm25"),
        "pm10": _extract_iaqi(iaqi, "pm10"),
        "o3": _extract_iaqi(iaqi, "o3"),
        "no2": _extract_iaqi(iaqi, "no2"),
        "so2": _extract_iaqi(iaqi, "so2"),
        "co": _extract_iaqi(iaqi, "co"),
        "uv_index": _extract_iaqi(iaqi, "uvi"),
        "raw_payload": payload,
    }
    logger.info(
        "Fetched AQICN feed for %s (station='%s'): AQI=%.0f, UV=%s",
        config.city_name,
        result["station_name"],
        result["aqi"],
        result["uv_index"],
    )
    return result


if __name__ == "__main__":
    cfg = load_config()
    feed = fetch_aqicn_feed(cfg)
    print("\n--- Normalized AQICN Summary ---")
    print({k: v for k, v in feed.items() if k != "raw_payload"})