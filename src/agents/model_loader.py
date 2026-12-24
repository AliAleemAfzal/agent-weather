"""Download and hydrate registered champion models from Hopsworks Model Registry."""

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import torch

from src.config import AppConfig
from src.feature_store.hopsworks_repo import connect_hopsworks
from src.processing.features import TARGET_COL_MAP, TARGET_SOURCE_COLS
from src.training.timeseries_models import WeatherLSTM

logger = logging.getLogger(__name__)

TARGET_COLS = [TARGET_COL_MAP[col] for col in TARGET_SOURCE_COLS]
CHAMPS_CACHE_DIR = Path("artifacts/models/downloaded_champions")


@dataclass
class LoadedChampion:
    """Hydrated champion estimator paired with its Hopsworks registry metadata."""

    target_col: str
    model_name: str
    version: int
    model_family: str
    val_rmse_ref: float
    metadata: dict[str, Any]
    local_dir: Path
    estimator: Any
    scalers: dict[str, Any] | None = None


def _select_best_registered_version(mr: Any, model_name: str) -> tuple[Any, float]:
    """Return the registered Hopsworks model version with lowest val_rmse (tie-break newest)."""
    try:
        models = mr.get_models(name=model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed querying Hopsworks Model Registry for '{model_name}': {exc}"
        ) from exc

    if not models:
        raise RuntimeError(
            f"No registered versions found for '{model_name}'. "
            "Run `python -m src.training.registry_gate` first."
        )

    best_model = None
    best_rmse = float("inf")
    best_version = -1

    for m in models:
        metrics = m.training_metrics or {}
        raw_rmse = metrics.get("val_rmse")
        if raw_rmse is None:
            continue
        rmse_val = float(raw_rmse)
        ver_val = int(m.version)
        if rmse_val < best_rmse or (rmse_val == best_rmse and ver_val > best_version):
            best_model = m
            best_rmse = rmse_val
            best_version = ver_val

    if best_model is None:
        raise RuntimeError(
            f"Model '{model_name}' exists in Hopsworks but lacks numeric 'val_rmse' metrics."
        )

    return best_model, best_rmse


def _download_and_cache_bundle(
    hw_model: Any,
    model_name: str,
    cache_root: Path,
) -> Path:
    """Cache a Hopsworks model bundle locally without relying on version-specific download kwargs."""
    version = int(hw_model.version)
    target_dir = cache_root / f"{model_name}_v{version}"
    if (target_dir / "metadata.json").exists():
        logger.info("Using cached bundle for %s v%d (%s)", model_name, version, target_dir.as_posix())
        return target_dir

    downloaded_path = Path(hw_model.download())
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(downloaded_path, target_dir, dirs_exist_ok=True)
    logger.info("Downloaded %s v%d to %s", model_name, version, target_dir.as_posix())
    return target_dir


def _hydrate_estimator(
    bundle_dir: Path,
    metadata: dict[str, Any],
) -> tuple[Any, dict[str, Any] | None]:
    """Reconstruct estimator object (and optional scalers) from bundle metadata.json."""
    family = metadata["model_family"]
    artifact_path = bundle_dir / metadata["artifact_file"]
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact file missing inside bundle: {artifact_path.as_posix()}")

    if family in ("ridge", "random_forest", "sarimax"):
        return joblib.load(artifact_path), None

    if family == "lstm_pytorch":
        scaler_path = bundle_dir / metadata["scaler_file"]
        if not scaler_path.exists():
            raise FileNotFoundError(
                f"LSTM scaler file missing inside bundle: {scaler_path.as_posix()}"
            )

        ckpt = torch.load(artifact_path, map_location="cpu", weights_only=True)
        model = WeatherLSTM(
            input_size=len(metadata["input_cols"]),
            hidden_size=int(metadata["hidden_size"]),
            output_size=len(metadata["target_cols"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        scalers = joblib.load(scaler_path)
        return model, scalers

    raise ValueError(f"Unsupported model_family in metadata.json: '{family}'")


def load_all_champions(
    config: AppConfig,
    target_cols: list[str] | None = None,
    cache_root: Path = CHAMPS_CACHE_DIR,
) -> dict[str, LoadedChampion]:
    """Load and hydrate the current Hopsworks champion model for every target column."""
    active_targets = target_cols if target_cols is not None else TARGET_COLS
    project, _ = connect_hopsworks(config)
    mr = project.get_model_registry()
    cache_root.mkdir(parents=True, exist_ok=True)

    champions: dict[str, LoadedChampion] = {}
    for target_col in active_targets:
        model_name = f"agentweather_{target_col}"
        hw_model, val_rmse = _select_best_registered_version(mr, model_name)
        bundle_dir = _download_and_cache_bundle(hw_model, model_name, cache_root)
        metadata = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
        estimator, scalers = _hydrate_estimator(bundle_dir, metadata)

        champions[target_col] = LoadedChampion(
            target_col=target_col,
            model_name=model_name,
            version=int(hw_model.version),
            model_family=str(metadata["model_family"]),
            val_rmse_ref=round(val_rmse, 6),
            metadata=metadata,
            local_dir=bundle_dir,
            estimator=estimator,
            scalers=scalers,
        )
        logger.info(
            "Loaded %-26s | v%d | %-14s | val_rmse=%.4f",
            model_name,
            int(hw_model.version),
            metadata["model_family"],
            val_rmse,
        )

    return champions