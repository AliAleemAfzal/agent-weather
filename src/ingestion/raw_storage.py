"""Immutable local raw JSON archiver (Bronze layer) for auditability and replay."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RAW_DATA_ROOT = Path("data/raw")


def save_raw_payload(
    source: str,
    payload: dict[str, Any],
    base_dir: Path = RAW_DATA_ROOT,
) -> Path:
    """Persist an untouched API JSON payload into a UTC date-partitioned directory."""
    now_utc = datetime.now(timezone.utc)
    date_partition = now_utc.strftime("%Y-%m-%d")
    timestamp_slug = now_utc.strftime("%Y%m%d_%H%M%SZ")

    target_dir = base_dir / source / date_partition
    target_dir.mkdir(parents=True, exist_ok=True)

    file_path = target_dir / f"{timestamp_slug}.json"
    file_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    logger.info("Archived raw payload to %s", file_path.as_posix())
    return file_path