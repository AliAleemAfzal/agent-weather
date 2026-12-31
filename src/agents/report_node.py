"""Node 3 (Weather Report Agent): Executive 24h brief fusing forecasts, alerts, and SHAP."""

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents.alert_node import ALERT_SNAPSHOT_FILE, make_alert_agent_node
from src.agents.forecast_node import FORECAST_SNAPSHOT_FILE, make_forecast_agent_node
from src.agents.llm_client import build_agent_call_log_row, call_groq_json
from src.agents.state import AgentWeatherState
from src.config import AppConfig, load_config
from src.feature_store.hopsworks_repo import (
    read_features_from_hopsworks,
    upsert_agent_call_logs,
)
from src.training.explainability import SHAP_SUMMARY_FILE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

REPORT_DIR = Path("artifacts/reports")
REPORT_JSON_FILE = REPORT_DIR / "latest_report.json"
REPORT_MD_FILE = REPORT_DIR / "latest_report.md"
NODE_NAME = "report_agent"

# Increased completion ceiling so reasoning models (e.g., openai/gpt-oss-120b) never truncate JSON
REPORT_MAX_TOKENS = 2000

_METRIC_NUMBER_RE = re.compile(
    r"(?:aqi\s*(?:of|at|around|near|:)?\s*(\d+(?:\.\d+)?))"
    r"|(?:uv(?:\s+index)?\s*(?:of|at|around|near|:)?\s*(\d+(?:\.\d+)?))"
    r"|(?:(-?\d+(?:\.\d+)?)\s*(?:°\s*c|deg(?:rees?)?\s*c|mm|m/s|km/h|%|µg/m³|ug/m3))",
    flags=re.IGNORECASE,
)
_SEVERE_WORD_RE = re.compile(
    r"(?<!no\s)(?<!not\s)(?<!below\s)(?<!avoid\s)\b(critical|hazardous|emergency)\b",
    flags=re.IGNORECASE,
)

RULE_THRESHOLDS_REF = {
    2.0, 5.0, 8.0, 10.0, 11.0, 12.0, 15.0, 36.0, 38.0, 42.0, 54.0,
    65.0, 90.0, 101.0, 151.0, 201.0, 301.0,
}

METRIC_DISPLAY = {
    "temp_c": ("Temperature", "°C"),
    "aqi": ("AQI (US-EPA)", "AQI"),
    "humidity_pct": ("Humidity", "%"),
    "precip_mm": ("Precipitation", "mm"),
    "is_raining": ("Rain Prob", "prob"),
    "uv_index": ("UV Index", "UV"),
    "wind_speed_ms": ("Wind Speed", "m/s"),
    "wind_deg": ("Wind Dir", "°"),
}


def _to_pkt_ts(ts_value: Any) -> pd.Timestamp:
    """Convert any timestamp string/object to Lahore PKT (UTC+5) without OS tzdata dependency."""
    ts = pd.Timestamp(ts_value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts + pd.Timedelta(hours=5)


def _load_current_conditions(config: AppConfig, city: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch the single newest observed row from weather_features_fg (non-fatal if unavailable)."""
    try:
        df = read_features_from_hopsworks(config, city=city)
        if df.empty:
            return None, f"weather_features_fg returned 0 rows for current snapshot ({city})."
        latest = df.sort_values("timestamp_utc").iloc[-1]
        ts_utc = pd.Timestamp(latest["timestamp_utc"])
        ts_utc = ts_utc.tz_localize("UTC") if ts_utc.tzinfo is None else ts_utc.tz_convert("UTC")
        snapshot = {
            "timestamp_utc": ts_utc.isoformat(),
            "timestamp_pkt": _to_pkt_ts(ts_utc).strftime("%Y-%m-%d %H:%M PKT"),
            "temp_c": round(float(latest["temp_c"]), 2),
            "humidity_pct": round(float(latest["humidity_pct"]), 1),
            "aqi": round(float(latest["aqi"]), 1),
            "pm25": round(float(latest["pm25"]), 1),
            "uv_index": round(float(latest["uv_index"]), 2),
            "precip_mm": round(float(latest["precip_mm"]), 2),
            "wind_speed_ms": round(float(latest["wind_speed_ms"]), 2),
        }
        return snapshot, None
    except Exception as exc:
        msg = f"Current conditions unavailable from Hopsworks ({exc}); report uses forecast context only."
        logger.warning(msg)
        return None, msg


def _load_shap_highlights(shap_path: Path = SHAP_SUMMARY_FILE) -> tuple[dict[str, Any], str | None]:
    """Extract compact top-3 global SHAP drivers + honesty provenance for key targets."""
    if not shap_path.exists():
        msg = f"SHAP file missing at {shap_path.as_posix()}; proceeding without driver highlights."
        logger.warning(msg)
        return {}, msg

    raw = json.loads(shap_path.read_text(encoding="utf-8"))
    key_targets = (
        "target_aqi_24h",
        "target_temp_c_24h",
        "target_humidity_pct_24h",
        "target_wind_speed_ms_24h",
    )
    highlights: dict[str, Any] = {}
    for tcol in key_targets:
        info = raw.get("targets", {}).get(tcol)
        if not info:
            continue
        top3 = list(info.get("top_10_mean_abs_shap", {}).items())[:3]
        local_top2 = info.get("local_explanation", {}).get("top_contributions", [])[:2]
        highlights[tcol] = {
            "champion_model_family": info.get("champion_model_family", "unknown"),
            "is_direct_champion_explanation": bool(info.get("is_direct_champion_explanation", False)),
            "explanation_note": info.get("explanation_note", ""),
            "top_3_global_drivers": {k: round(float(v), 3) for k, v in top3},
            "latest_local_factors": local_top2,
        }
    return highlights, None


def compute_commute_windows(
    forecasts: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Deterministically aggregate morning (07-10 PKT) and evening (17-20 PKT) forecast windows."""
    windows_def = {
        "morning_commute_07_10_pkt": set(range(7, 11)),
        "evening_commute_17_20_pkt": set(range(17, 21)),
    }
    tracked = ("aqi", "temp_c", "humidity_pct", "precip_mm", "wind_speed_ms")
    out: dict[str, dict[str, Any]] = {}

    for label, target_hours in windows_def.items():
        stats: dict[str, Any] = {}
        for metric in tracked:
            entries = [
                e
                for e in forecasts.get(metric, [])
                if _to_pkt_ts(e["target_timestamp_utc"]).hour in target_hours
            ]
            if not entries:
                continue
            vals = [float(e["predicted_value"]) for e in entries]
            stats[metric] = {
                "mean": round(sum(vals) / len(vals), 2),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
            }
        out[label] = stats
    return out


def _collect_allowed_numbers(
    current_cond: dict[str, Any] | None,
    forecast_summary: dict[str, Any],
    commute_windows: dict[str, dict[str, Any]],
    alerts: list[dict[str, Any]],
    shap_highlights: dict[str, Any],
) -> set[float]:
    allowed = set(RULE_THRESHOLDS_REF)

    if current_cond:
        for k in ("temp_c", "humidity_pct", "aqi", "pm25", "uv_index", "precip_mm", "wind_speed_ms"):
            if k in current_cond and current_cond[k] is not None:
                v = float(current_cond[k])
                allowed.add(v)
                if k == "wind_speed_ms":
                    allowed.add(v * 3.6)

    for metric, s in forecast_summary.items():
        for k in ("h1_value", "h24_value", "min_24h", "max_24h", "mean_24h"):
            if k in s and s[k] is not None:
                v = float(s[k])
                allowed.add(v)
                if metric == "wind_speed_ms":
                    allowed.add(v * 3.6)
                elif metric == "is_raining":
                    allowed.add(v * 100.0)

    for win_stats in commute_windows.values():
        for metric, mstats in win_stats.items():
            for v in mstats.values():
                fv = float(v)
                allowed.add(fv)
                if metric == "wind_speed_ms":
                    allowed.add(fv * 3.6)

    for a in alerts:
        allowed.add(float(a["peak_value"]))
        allowed.add(float(a["threshold"]))
        if a["unit"] == "m/s":
            allowed.add(float(a["peak_value"]) * 3.6)
        elif a["unit"] == "prob":
            allowed.add(float(a["peak_value"]) * 100.0)

    for info in shap_highlights.values():
        for val in info.get("top_3_global_drivers", {}).values():
            allowed.add(float(val))
        for factor in info.get("latest_local_factors", []):
            if "feature_value" in factor:
                allowed.add(float(factor["feature_value"]))
            if "shap_value" in factor:
                allowed.add(float(factor["shap_value"]))

    return allowed


def validate_report_json(
    parsed: dict[str, Any],
    overall_severity: str,
    allowed_numbers: set[float],
) -> tuple[bool, str]:
    """Validate required report schema, severity honesty, and unit-tagged numeric grounding."""
    required_str_fields = (
        "executive_title",
        "executive_summary",
        "commute_outlook",
        "health_guidance",
        "model_driver_insight",
    )
    for field in required_str_fields:
        val = parsed.get(field)
        if not isinstance(val, str) or not val.strip():
            return False, f"missing_{field}"

    takeaways = parsed.get("key_takeaways")
    if (
        not isinstance(takeaways, list)
        or not (2 <= len(takeaways) <= 5)
        or not all(isinstance(t, str) and t.strip() for t in takeaways)
    ):
        return False, "invalid_key_takeaways"

    combined = " ".join([parsed[f] for f in required_str_fields] + list(takeaways))
    if overall_severity in ("NONE", "LOW") and _SEVERE_WORD_RE.search(combined):
        return False, "severity_inflation_detected"

    for match in _METRIC_NUMBER_RE.finditer(combined):
        num_str = next((g for g in match.groups() if g is not None), None)
        if num_str is None:
            continue
        val = float(num_str)
        if not any(abs(val - ref) <= max(1.0, abs(ref) * 0.05) for ref in allowed_numbers):
            return False, f"ungrounded_number_{val}"

    return True, "passed"


def _build_deterministic_report(
    city: str,
    issued_pkt: str,
    overall_severity: str,
    current_cond: dict[str, Any] | None,
    forecast_summary: dict[str, Any],
    commute_windows: dict[str, dict[str, Any]],
    alerts: list[dict[str, Any]],
    shap_highlights: dict[str, Any],
) -> dict[str, Any]:
    """Produce a guaranteed-accurate executive brief without requiring an LLM."""
    temp_s = forecast_summary.get("temp_c", {})
    aqi_s = forecast_summary.get("aqi", {})

    curr_line = (
        f"Latest observation ({current_cond['timestamp_pkt']}): "
        f"{current_cond['temp_c']}°C, AQI {current_cond['aqi']}, "
        f"PM2.5 {current_cond['pm25']} µg/m³, humidity {current_cond['humidity_pct']}%, "
        f"wind {current_cond['wind_speed_ms']} m/s."
        if current_cond
        else "Live observation snapshot unavailable; brief reflects forecasted 24-hour trajectories."
    )

    alert_clause = (
        f"{len(alerts)} deterministic alert(s) triggered (overall severity: {overall_severity}), "
        f"led by {alerts[0]['title']} peaking at {alerts[0]['peak_value']} {alerts[0]['unit']}."
        if alerts
        else "Zero safety-threshold alerts triggered across the next 24 hours."
    )

    morn = commute_windows.get("morning_commute_07_10_pkt", {})
    eve = commute_windows.get("evening_commute_17_20_pkt", {})
    commute_parts = []
    if morn.get("aqi") and morn.get("temp_c"):
        commute_parts.append(
            f"Morning (07:00-10:59 PKT) averages AQI {morn['aqi']['mean']} and {morn['temp_c']['mean']}°C."
        )
    if eve.get("aqi") and eve.get("temp_c"):
        commute_parts.append(
            f"Evening (17:00-20:59 PKT) averages AQI {eve['aqi']['mean']} and {eve['temp_c']['mean']}°C."
        )
    commute_text = " ".join(commute_parts) or "Commute windows not yet covered by forecast horizon."

    health_text = (
        alerts[0]["recommended_action"]
        if alerts
        else "Air quality and weather metrics sit inside standard comfort ranges; continue normal routines."
    )

    aqi_shap = shap_highlights.get("target_aqi_24h")
    temp_shap = shap_highlights.get("target_temp_c_24h")
    driver_bits = []
    if aqi_shap and aqi_shap.get("top_3_global_drivers"):
        top_feats = ", ".join(aqi_shap["top_3_global_drivers"].keys())
        mode = (
            "direct champion"
            if aqi_shap["is_direct_champion_explanation"]
            else f"Random Forest surrogate (champion: {aqi_shap['champion_model_family']})"
        )
        driver_bits.append(f"AQI drivers ({mode}): {top_feats}.")
    if temp_shap and temp_shap.get("top_3_global_drivers"):
        top_feats = ", ".join(temp_shap["top_3_global_drivers"].keys())
        mode = (
            "direct champion"
            if temp_shap["is_direct_champion_explanation"]
            else f"Random Forest surrogate (champion: {temp_shap['champion_model_family']})"
        )
        driver_bits.append(f"Temperature drivers ({mode}): {top_feats}.")
    driver_text = " ".join(driver_bits) or "SHAP driver summaries are not currently loaded."

    takeaways = [
        (
            f"24h Temperature range: {temp_s.get('min_24h', 'N/A')}°C to {temp_s.get('max_24h', 'N/A')}°C."
            if temp_s
            else "Temperature forecast loaded."
        ),
        (
            f"24h AQI range: {aqi_s.get('min_24h', 'N/A')} to {aqi_s.get('max_24h', 'N/A')} (mean {aqi_s.get('mean_24h', 'N/A')})."
            if aqi_s
            else "AQI forecast loaded."
        ),
        alert_clause,
    ]

    return {
        "executive_title": f"{city} 24-Hour Weather & Air-Quality Brief ({issued_pkt})",
        "executive_summary": f"{curr_line} {alert_clause}",
        "commute_outlook": commute_text,
        "health_guidance": health_text,
        "model_driver_insight": driver_text,
        "key_takeaways": takeaways,
    }


def _synthesize_report_with_groq(
    config: AppConfig,
    city: str,
    issued_pkt: str,
    overall_severity: str,
    current_cond: dict[str, Any] | None,
    forecast_summary: dict[str, Any],
    commute_windows: dict[str, dict[str, Any]],
    alerts: list[dict[str, Any]],
    shap_highlights: dict[str, Any],
    disable_llm: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Generate structured daily brief via Groq, validating grounding before accepting."""
    system_prompt = (
        "You are AgentWeather's concise meteorological and air-quality briefing writer. "
        "ONLY cite numbers, thresholds, times, and severities present in the provided JSON facts. "
        "Never invent values or raise alert severity. "
        "When mentioning SHAP drivers, accurately note whether the explanation is a Random Forest surrogate "
        "if is_direct_champion_explanation is false. "
        "Respond strictly with a JSON object containing exact keys: "
        '"executive_title" (string, <= 120 chars), '
        '"executive_summary" (string, 2-3 sentences), '
        '"commute_outlook" (string, 2 concise sentences covering morning and evening PKT windows), '
        '"health_guidance" (string, 1-2 actionable sentences), '
        '"model_driver_insight" (string, 1-2 sentences grounded in shap_highlights), and '
        '"key_takeaways" (list of 3 short strings).'
    )
    facts = {
        "city": city,
        "issued_pkt": issued_pkt,
        "overall_severity": overall_severity,
        "current_conditions": current_cond,
        "forecast_summary_24h": forecast_summary,
        "commute_windows_pkt": commute_windows,
        "alerts_triggered": alerts,
        "shap_highlights": shap_highlights,
    }
    user_prompt = f"Write the daily executive weather brief strictly from these facts:\n{json.dumps(facts, indent=2)}"

    llm_res = call_groq_json(
        config=config,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=REPORT_MAX_TOKENS,
        disable_llm=disable_llm,
    )

    allowed = _collect_allowed_numbers(current_cond, forecast_summary, commute_windows, alerts, shap_highlights)
    if not llm_res.used_fallback and llm_res.parsed_json is not None:
        is_valid, reason = validate_report_json(llm_res.parsed_json, overall_severity, allowed)
        if is_valid:
            report = {
                "executive_title": llm_res.parsed_json["executive_title"].strip(),
                "executive_summary": llm_res.parsed_json["executive_summary"].strip(),
                "commute_outlook": llm_res.parsed_json["commute_outlook"].strip(),
                "health_guidance": llm_res.parsed_json["health_guidance"].strip(),
                "model_driver_insight": llm_res.parsed_json["model_driver_insight"].strip(),
                "key_takeaways": [t.strip() for t in llm_res.parsed_json["key_takeaways"][:4]],
                "source": "groq",
                "validation_status": "passed",
                "model_name": llm_res.model_name,
            }
            return report, llm_res

        logger.warning("Groq report failed grounding check (%s); falling back to deterministic brief.", reason)
        llm_res.used_fallback = True
        llm_res.status = f"fallback_validation_{reason}"
        llm_res.error_message = f"Rejected by grounding guard: {reason}"[:300]

    fallback = _build_deterministic_report(
        city, issued_pkt, overall_severity, current_cond, forecast_summary, commute_windows, alerts, shap_highlights
    )
    fallback.update(
        {
            "source": "deterministic_fallback",
            "validation_status": llm_res.status,
            "model_name": llm_res.model_name,
        }
    )
    return fallback, llm_res


def render_report_markdown(snapshot: dict[str, Any]) -> str:
    """Render clean Markdown brief pairing validated narrative with Python-generated metric tables."""
    rep = snapshot["report"]
    lines = [
        f"# {rep['executive_title']}",
        "",
        (
            f"**City:** {snapshot['city']} | **Issued:** {snapshot['issued_pkt']} | "
            f"**Alert Severity:** `{snapshot['alert_severity']}` | "
            f"**Source:** `{rep['source']}` (`{rep['validation_status']}`)"
        ),
        "",
        "## Executive Summary",
        rep["executive_summary"],
        "",
        "## 24-Hour Forecast Snapshot (Verified Python Output)",
        "| Metric | h+1 | h+24 | Min 24h | Max 24h | Mean 24h | Champion |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for metric, s in snapshot["forecast_summary_24h"].items():
        label, unit = METRIC_DISPLAY.get(metric, (metric, ""))
        lines.append(
            f"| {label} ({unit}) | {s['h1_value']:.2f} | {s['h24_value']:.2f} | "
            f"{s['min_24h']:.2f} | {s['max_24h']:.2f} | {s['mean_24h']:.2f} | `{s['model_family']}` v{s['model_version']} |"
        )

    lines.extend(
        [
            "",
            "## Commute Outlook (PKT)",
            rep["commute_outlook"],
            "",
            "## Health & Safety Guidance",
            rep["health_guidance"],
            "",
            "## What Drives the Forecast (SHAP Provenance)",
            rep["model_driver_insight"],
            "",
            "## Key Takeaways",
        ]
    )
    for item in rep["key_takeaways"]:
        lines.append(f"* {item}")

    if snapshot["alerts_triggered"]:
        lines.extend(["", "## Triggered Alert Rules"])
        for a in snapshot["alerts_triggered"]:
            lines.append(
                f"* **[{a['severity']}] {a['title']}** — peak `{a['peak_value']} {a['unit']}` "
                f"around {a['peak_time_pkt']} ({a['hours_triggered']}h)"
            )

    lines.append("")
    return "\n".join(lines)


def make_report_agent_node(config: AppConfig, disable_llm: bool = False):
    """Factory returning LangGraph Node 3 (Weather Report Agent) bound to AppConfig."""

    def report_agent_node(state: AgentWeatherState) -> dict[str, Any]:
        node_errors: list[str] = []
        forecasts = state.get("forecasts") or {}
        if not forecasts:
            raise ValueError("state['forecasts'] is empty; run Forecast Agent before Report Agent.")

        city = state.get("city") or config.city_name
        issued_at_utc = state.get("issued_at_utc") or datetime.now(timezone.utc).isoformat()
        issued_pkt = _to_pkt_ts(issued_at_utc).strftime("%Y-%m-%d %H:%M PKT")
        run_id = state.get("run_id") or f"run_{pd.Timestamp(issued_at_utc).strftime('%Y%m%d%H')}"
        dry_run = bool(state.get("dry_run", False))
        forecast_summary = state.get("forecast_summary") or {}
        alerts = state.get("alerts") or []
        overall_severity = state.get("alert_severity") or (alerts[0]["severity"] if alerts else "NONE")

        current_cond, cond_err = _load_current_conditions(config, city)
        if cond_err:
            node_errors.append(cond_err)

        shap_highlights, shap_err = _load_shap_highlights()
        if shap_err:
            node_errors.append(shap_err)

        commute_windows = compute_commute_windows(forecasts)
        report, llm_res = _synthesize_report_with_groq(
            config=config,
            city=city,
            issued_pkt=issued_pkt,
            overall_severity=overall_severity,
            current_cond=current_cond,
            forecast_summary=forecast_summary,
            commute_windows=commute_windows,
            alerts=alerts,
            shap_highlights=shap_highlights,
            disable_llm=disable_llm,
        )

        if llm_res.used_fallback and llm_res.status != "fallback_disabled":
            node_errors.append(f"Report Agent LLM fallback triggered ({llm_res.status}): {llm_res.error_message}")

        log_row = build_agent_call_log_row(llm_res, run_id=run_id, city=city, node_name=NODE_NAME)
        if not dry_run:
            upsert_agent_call_logs(config, pd.DataFrame([log_row]), wait_for_job=True)
        else:
            logger.info("DRY RUN: skipped agent_call_logs_fg write for %s (status=%s).", NODE_NAME, llm_res.status)

        snapshot = {
            "run_id": run_id,
            "city": city,
            "issued_at_utc": issued_at_utc,
            "issued_pkt": issued_pkt,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run,
            "alert_severity": overall_severity,
            "current_conditions": current_cond,
            "forecast_summary_24h": forecast_summary,
            "commute_windows_pkt": commute_windows,
            "alerts_triggered": alerts,
            "shap_highlights": shap_highlights,
            "report": report,
            "llm_telemetry": log_row,
        }
        md_text = render_report_markdown(snapshot)

        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_FILE.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        REPORT_MD_FILE.write_text(md_text, encoding="utf-8")
        logger.info(
            "Saved report artifacts (source=%s, status=%s) to %s",
            report["source"],
            llm_res.status,
            REPORT_DIR.as_posix(),
        )

        return {
            "weather_report": report,
            "llm_model_used": llm_res.model_name,
            "errors": node_errors,
        }

    return report_agent_node


def run_report_graph(
    dry_run: bool = False,
    disable_llm: bool = False,
    chain_all: bool = False,
) -> AgentWeatherState:
    """Execute Node 3 standalone (from snapshots) or chained as Forecast -> Alert -> Report."""
    cfg = load_config(require_db=False)
    builder = StateGraph(AgentWeatherState)

    if chain_all:
        builder.add_node("forecast_agent", make_forecast_agent_node(cfg))
        builder.add_node("alert_agent", make_alert_agent_node(cfg, disable_llm=disable_llm))
        builder.add_node("report_agent", make_report_agent_node(cfg, disable_llm=disable_llm))
        builder.add_edge(START, "forecast_agent")
        builder.add_edge("forecast_agent", "alert_agent")
        builder.add_edge("alert_agent", "report_agent")
        builder.add_edge("report_agent", END)
        initial_state: AgentWeatherState = {
            "city": cfg.city_name,
            "dry_run": dry_run,
            "errors": [],
        }
    else:
        if not FORECAST_SNAPSHOT_FILE.exists() or not ALERT_SNAPSHOT_FILE.exists():
            raise FileNotFoundError(
                "Missing latest_forecast.json or latest_alerts.json. "
                "Run Days 14 & 15 nodes first or pass `--chain-all`."
            )
        fc_snap = json.loads(FORECAST_SNAPSHOT_FILE.read_text(encoding="utf-8"))
        al_snap = json.loads(ALERT_SNAPSHOT_FILE.read_text(encoding="utf-8"))
        if fc_snap.get("run_id") != al_snap.get("run_id"):
            logger.warning(
                "Snapshot run_id mismatch (forecast=%s vs alerts=%s); consider running `--chain-all`.",
                fc_snap.get("run_id"),
                al_snap.get("run_id"),
            )

        builder.add_node("report_agent", make_report_agent_node(cfg, disable_llm=disable_llm))
        builder.add_edge(START, "report_agent")
        builder.add_edge("report_agent", END)
        initial_state = {
            "run_id": fc_snap["run_id"],
            "city": fc_snap["city"],
            "issued_at_utc": fc_snap["issued_at_utc"],
            "dry_run": dry_run,
            "forecasts": fc_snap["forecasts"],
            "forecast_summary": fc_snap["summary"],
            "alerts": al_snap["alerts"],
            "alert_severity": al_snap["alert_severity"],
            "errors": [],
        }

    graph = builder.compile()
    return graph.invoke(initial_state)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentWeather LangGraph Node 3 (Weather Report Agent).")
    parser.add_argument("--dry-run", action="store_true", help="Skip Hopsworks writes while saving local JSON/MD report.")
    parser.add_argument("--no-llm", action="store_true", help="Bypass Groq and generate deterministic brief.")
    parser.add_argument("--chain-all", action="store_true", help="Chain Nodes 1 -> 2 -> 3 end-to-end.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    state_out = run_report_graph(
        dry_run=args.dry_run,
        disable_llm=args.no_llm,
        chain_all=args.chain_all,
    )
    snap = json.loads(REPORT_JSON_FILE.read_text(encoding="utf-8"))
    tel = snap["llm_telemetry"]
    rep = snap["report"]

    print(f"\n--- LangGraph Node 3: Weather Report Agent ({'DRY RUN' if args.dry_run else 'LIVE TELEMETRY WRITE'}) ---")
    print(f"City: {state_out['city']} | Severity: {snap['alert_severity']} | Source: {rep['source']} | Status: {tel['status']}")
    print(f"Latency: {tel['latency_ms']:.1f} ms | Prompt Tok: {tel['prompt_tokens']} | Comp Tok: {tel['completion_tokens']} | Total: {tel['total_tokens']}\n")
    print(f"Title   : {rep['executive_title']}")
    print(f"Summary : {rep['executive_summary']}")
    print(f"Commute : {rep['commute_outlook']}")
    print(f"Health  : {rep['health_guidance']}")
    print(f"Drivers : {rep['model_driver_insight']}")
    print("Takeaways:")
    for t in rep["key_takeaways"]:
        print(f"  - {t}")
    if state_out.get("errors"):
        print(f"\nWarnings ({len(state_out['errors'])}):")
        for err in state_out["errors"]:
            print(f"  - {err}")