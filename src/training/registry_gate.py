"""Unified champion selector and Hopsworks Model Registry promotion gate."""

import argparse
import json
import logging
import math
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import load_config
from src.feature_store.hopsworks_repo import connect_hopsworks
from src.processing.features import TARGET_COL_MAP, TARGET_SOURCE_COLS
from src.training.classical_models import (
    CLASSICAL_MODELS_DIR,
    METRICS_OUTPUT_FILE as CLASSICAL_METRICS_FILE,
    MODELS_OUTPUT_DIR,
)
from src.training.eda_and_baseline import EDA_OUTPUT_DIR
from src.training.timeseries_models import (
    LSTM_MODELS_DIR,
    SARIMAX_MODELS_DIR,
    TS_METRICS_OUTPUT_FILE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TARGET_COLS = [TARGET_COL_MAP[col] for col in TARGET_SOURCE_COLS]
BASELINE_METRICS_FILE = EDA_OUTPUT_DIR / "baseline_metrics.json"
MANIFEST_OUTPUT_FILE = MODELS_OUTPUT_DIR / "champion_manifest.json"
MIN_RMSE_IMPROVEMENT_DELTA = 1e-4


def _load_json(path: Path, hint_cmd: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing '{path.as_posix()}'. Run `{hint_cmd}` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_skill_vs_naive(model_rmse: float, naive_rmse: float) -> float:
    """Normalized RMSE improvement ratio relative to same-slice 24h naive baseline."""
    if naive_rmse <= 0.0:
        return 0.0 if model_rmse == 0.0 else -1.0
    return round((naive_rmse - model_rmse) / naive_rmse, 6)


def _sanitize_hw_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Filter metrics strictly to finite float values required by Hopsworks Model Registry."""
    clean: dict[str, float] = {}
    for key, val in metrics.items():
        if val is None or isinstance(val, bool):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            clean[key] = round(fval, 6)
    return clean


def _build_candidates_for_target(
    target_col: str,
    baseline_data: dict[str, Any],
    classical_data: dict[str, Any],
    ts_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect all 4 trained model candidates across 3 families for one target."""
    candidates: list[dict[str, Any]] = []

    cls_target = classical_data["metrics_by_target"][target_col]
    cls_naive_rmse = float(baseline_data["metrics"][target_col]["rmse"])

    for family in ("ridge", "random_forest"):
        m = cls_target[family]
        rmse = float(m["rmse"])
        candidates.append(
            {
                "model_family": family,
                "target_col": target_col,
                "rmse": rmse,
                "mae": float(m["mae"]),
                "r2": m.get("r2"),
                "circular_mae_deg": m.get("circular_mae_deg"),
                "n_samples": int(m["n_samples"]),
                "naive_rmse": cls_naive_rmse,
                "skill_vs_naive": _compute_skill_vs_naive(rmse, cls_naive_rmse),
                "beats_naive": bool(rmse < cls_naive_rmse),
            }
        )

    sar_target = ts_data["sarimax_metrics_by_target"][target_col]
    sar_m = sar_target["sarimax"]
    sar_naive_rmse = float(sar_target["naive_same_slice"]["rmse"])
    sar_rmse = float(sar_m["rmse"])
    candidates.append(
        {
            "model_family": "sarimax",
            "target_col": target_col,
            "rmse": sar_rmse,
            "mae": float(sar_m["mae"]),
            "r2": sar_m.get("r2"),
            "circular_mae_deg": sar_m.get("circular_mae_deg"),
            "n_samples": int(sar_m["n_samples"]),
            "naive_rmse": sar_naive_rmse,
            "skill_vs_naive": _compute_skill_vs_naive(sar_rmse, sar_naive_rmse),
            "beats_naive": bool(sar_rmse < sar_naive_rmse),
            "order": sar_target.get("order"),
            "seasonal_order": sar_target.get("seasonal_order"),
        }
    )

    lstm_target = ts_data["lstm"]["metrics_by_target"][target_col]
    lstm_m = lstm_target["lstm"]
    lstm_naive_rmse = float(lstm_target["naive_same_slice"]["rmse"])
    lstm_rmse = float(lstm_m["rmse"])
    candidates.append(
        {
            "model_family": "lstm_pytorch",
            "target_col": target_col,
            "rmse": lstm_rmse,
            "mae": float(lstm_m["mae"]),
            "r2": lstm_m.get("r2"),
            "circular_mae_deg": lstm_m.get("circular_mae_deg"),
            "n_samples": int(lstm_m["n_samples"]),
            "naive_rmse": lstm_naive_rmse,
            "skill_vs_naive": _compute_skill_vs_naive(lstm_rmse, lstm_naive_rmse),
            "beats_naive": bool(lstm_rmse < lstm_naive_rmse),
        }
    )

    return candidates


def select_best_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select winning model by highest skill vs. same-slice naive, tie-breaking by lowest RMSE."""
    return min(
        candidates,
        key=lambda c: (-c["skill_vs_naive"], c["rmse"]),
    )


def _stage_model_bundle(
    staging_dir: Path,
    winner: dict[str, Any],
    classical_data: dict[str, Any],
    ts_data: dict[str, Any],
) -> dict[str, Any]:
    """Copy winning model weights and write self-contained metadata.json into staging_dir."""
    target_col = winner["target_col"]
    family = winner["model_family"]

    metadata: dict[str, Any] = {
        "target_col": target_col,
        "model_family": family,
        "val_rmse": winner["rmse"],
        "val_mae": winner["mae"],
        "val_r2": winner["r2"],
        "naive_rmse": winner["naive_rmse"],
        "skill_vs_naive": winner["skill_vs_naive"],
        "beats_naive": winner["beats_naive"],
        "eval_n_samples": winner["n_samples"],
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if family in ("ridge", "random_forest"):
        src_path = CLASSICAL_MODELS_DIR / family / f"{target_col}.joblib"
        if not src_path.exists():
            raise FileNotFoundError(f"Missing classical weight file: {src_path.as_posix()}")
        shutil.copy2(src_path, staging_dir / "model.joblib")
        metadata["artifact_file"] = "model.joblib"
        metadata["feature_cols"] = classical_data["feature_cols"]

    elif family == "sarimax":
        src_path = SARIMAX_MODELS_DIR / f"{target_col}.joblib"
        if not src_path.exists():
            raise FileNotFoundError(f"Missing SARIMAX weight file: {src_path.as_posix()}")
        shutil.copy2(src_path, staging_dir / "model.joblib")
        metadata["artifact_file"] = "model.joblib"
        metadata["order"] = winner.get("order")
        metadata["seasonal_order"] = winner.get("seasonal_order")

    elif family == "lstm_pytorch":
        pt_src = LSTM_MODELS_DIR / "weather_lstm_24h.pt"
        scaler_src = LSTM_MODELS_DIR / "lstm_scalers.joblib"
        if not pt_src.exists() or not scaler_src.exists():
            raise FileNotFoundError(
                "Missing LSTM checkpoint or scaler bundle under artifacts/models/lstm/."
            )
        shutil.copy2(pt_src, staging_dir / "weather_lstm_24h.pt")
        shutil.copy2(scaler_src, staging_dir / "lstm_scalers.joblib")

        lstm_cfg = ts_data["lstm"]
        metadata["artifact_file"] = "weather_lstm_24h.pt"
        metadata["scaler_file"] = "lstm_scalers.joblib"
        metadata["input_cols"] = lstm_cfg["input_cols"]
        metadata["target_cols"] = lstm_cfg["target_cols"]
        metadata["target_index"] = lstm_cfg["target_cols"].index(target_col)
        metadata["seq_len"] = lstm_cfg["seq_len"]
        metadata["hidden_size"] = lstm_cfg["hidden_size"]

    else:
        raise ValueError(f"Unknown model family: {family}")

    (staging_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _get_current_champion(mr: Any, model_name: str) -> dict[str, Any] | None:
    """Return lowest-val_rmse registered version from Hopsworks, or None on cold start."""
    try:
        models = mr.get_models(name=model_name)
    except Exception as exc:
        err_text = str(exc).lower()
        if "404" in err_text or "not found" in err_text or "does not exist" in err_text:
            return None
        raise

    if not models:
        return None

    best_entry: dict[str, Any] | None = None
    for m in models:
        metrics = m.training_metrics or {}
        raw_rmse = metrics.get("val_rmse")
        if raw_rmse is None:
            continue
        val_rmse = float(raw_rmse)
        if best_entry is None or val_rmse < best_entry["val_rmse"]:
            best_entry = {
                "version": int(m.version),
                "val_rmse": val_rmse,
            }
    return best_entry


def run_registry_promotion_gate(
    dry_run: bool = False,
    min_delta: float = MIN_RMSE_IMPROVEMENT_DELTA,
) -> dict[str, Any]:
    """Compare all 3 model families per target and promote only strict RMSE improvements."""
    baseline_data = _load_json(BASELINE_METRICS_FILE, "python -m src.training.eda_and_baseline")
    classical_data = _load_json(CLASSICAL_METRICS_FILE, "python -m src.training.classical_models")
    ts_data = _load_json(TS_METRICS_OUTPUT_FILE, "python -m src.training.timeseries_models")

    mr = None
    if not dry_run:
        cfg = load_config(require_db=False)
        project, _ = connect_hopsworks(cfg)
        mr = project.get_model_registry()
        logger.info("Connected to Hopsworks Model Registry (%s)", project.name)

    decisions: dict[str, Any] = {}

    for target_col in TARGET_COLS:
        candidates = _build_candidates_for_target(
            target_col, baseline_data, classical_data, ts_data
        )
        winner = select_best_candidate(candidates)
        model_name = f"agentweather_{target_col}"

        decision_entry: dict[str, Any] = {
            "hopsworks_model_name": model_name,
            "winner_family": winner["model_family"],
            "candidate_rmse": winner["rmse"],
            "candidate_mae": winner["mae"],
            "candidate_r2": winner["r2"],
            "naive_rmse": winner["naive_rmse"],
            "skill_vs_naive": winner["skill_vs_naive"],
            "beats_naive": winner["beats_naive"],
            "eval_n_samples": winner["n_samples"],
            "action": "DRY_RUN",
            "registered_version": None,
            "previous_champion_rmse": None,
            "all_candidates": [
                {
                    "family": c["model_family"],
                    "rmse": c["rmse"],
                    "skill_vs_naive": c["skill_vs_naive"],
                    "n_samples": c["n_samples"],
                }
                for c in candidates
            ],
        }

        if dry_run or mr is None:
            decisions[target_col] = decision_entry
            continue

        champion = _get_current_champion(mr, model_name)
        if champion is not None:
            decision_entry["previous_champion_rmse"] = champion["val_rmse"]
            if winner["rmse"] >= (champion["val_rmse"] - min_delta):
                decision_entry["action"] = "SKIPPED_NO_IMPROVEMENT"
                decision_entry["registered_version"] = champion["version"]
                logger.info(
                    "SKIP  %-25s | Candidate %s RMSE=%.4f >= Champion v%d RMSE=%.4f",
                    target_col,
                    winner["model_family"],
                    winner["rmse"],
                    champion["version"],
                    champion["val_rmse"],
                )
                decisions[target_col] = decision_entry
                continue
            action = "PROMOTED"
        else:
            action = "FIRST_REGISTRATION"

        hw_metrics = _sanitize_hw_metrics(
            {
                "val_rmse": winner["rmse"],
                "val_mae": winner["mae"],
                "val_r2": winner["r2"],
                "naive_rmse": winner["naive_rmse"],
                "skill_vs_naive": winner["skill_vs_naive"],
                "circular_mae_deg": winner.get("circular_mae_deg"),
                "eval_n_samples": winner["n_samples"],
            }
        )
        description = (
            f"AgentWeather 24h-ahead champion for {target_col} "
            f"(family={winner['model_family']}, skill_vs_naive={winner['skill_vs_naive']:+.2%})."
        )

        with tempfile.TemporaryDirectory(prefix=f"aw_{target_col}_") as tmp_dir:
            staging_path = Path(tmp_dir)
            _stage_model_bundle(staging_path, winner, classical_data, ts_data)

            hw_model = mr.python.create_model(
                name=model_name,
                metrics=hw_metrics,
                description=description,
            )
            saved_model = hw_model.save(str(staging_path))
            registered_version = int((saved_model or hw_model).version)

        decision_entry["action"] = action
        decision_entry["registered_version"] = registered_version
        logger.info(
            "PUSH  %-25s | %s -> %s v%d (%s, RMSE=%.4f, skill=%+.2f%%)",
            target_col,
            action,
            model_name,
            registered_version,
            winner["model_family"],
            winner["rmse"],
            winner["skill_vs_naive"] * 100.0,
        )
        decisions[target_col] = decision_entry

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "min_improvement_delta": min_delta,
        "targets": decisions,
    }
    MODELS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUTPUT_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved champion manifest to %s", MANIFEST_OUTPUT_FILE.as_posix())
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select winning model family per target and gate Hopsworks Model Registry promotions."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run selection leaderboard and write manifest without uploading to Hopsworks.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = run_registry_promotion_gate(dry_run=args.dry_run)

    mode_label = "DRY RUN" if args.dry_run else "LIVE HOPSWORKS PROMOTION"
    print(f"\n--- Champion Selection & Model Registry Gate ({mode_label}) ---")
    print(
        f"{'Target':<26} {'Winner':<15} {'RMSE':>8} {'Naive':>8} {'Skill':>9} {'Action':<23} {'Ver':>4}"
    )
    print("-" * 100)
    for target, info in result["targets"].items():
        ver_str = "-" if info["registered_version"] is None else f"v{info['registered_version']}"
        print(
            f"{target:<26} "
            f"{info['winner_family']:<15} "
            f"{info['candidate_rmse']:>8.4f} "
            f"{info['naive_rmse']:>8.4f} "
            f"{info['skill_vs_naive'] * 100.0:>+8.2f}% "
            f"{info['action']:<23} "
            f"{ver_str:>4}"
        )