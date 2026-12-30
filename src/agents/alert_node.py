"""Node 2 (Alert Agent): Deterministic weather/AQI alerts + grounded Groq advisories."""

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents.forecast_node import FORECAST_SNAPSHOT_FILE, make_forecast_agent_node
from src.agents.llm_client import build_agent_call_log_row, call_groq_json
from src.agents.state import AgentWeatherState
from src.config import AppConfig, load_config
from src.feature_store.hopsworks_repo import upsert_agent_call_logs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ALERT_SNAPSHOT_FILE = Path("artifacts/alerts/latest_alerts.json")
NODE_NAME = "alert_agent"

SEVERITY_RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

# Match numbers tied to weather metrics/units (ignores benign durations like "24-hour")
_METRIC_NUMBER_RE = re.compile(
    r"(?:aqi\s*(?:of|at|around|near|:)?\s*(\d+(?:\.\d+)?))"
    r"|(?:uv(?:\s+index)?\s*(?:of|at|around|near|:)?\s*(\d+(?:\.\d+)?))"
    r"|(?:(-?\d+(?:\.\d+)?)\s*(?:°\s*c|deg(?:rees?)?\s*c|mm|m/s|km/h|%))",
    flags=re.IGNORECASE,
)
_SEVERE_WORD_RE = re.compile(
    r"(?<!no\s)(?<!not\s)\b(critical|hazardous|emergency)\b",
    flags=re.IGNORECASE,
)

RULE_THRESHOLDS_REF = {
    2.0, 5.0, 8.0, 10.0, 11.0, 12.0, 15.0, 36.0, 38.0, 42.0, 54.0,
    65.0, 90.0, 101.0, 151.0, 201.0, 301.0,
}


def _to_pkt_str(ts_utc: str) -> str:
    """Format an ISO UTC timestamp into Lahore local time (PKT = UTC+5) without OS tzdata dependency."""
    ts = pd.Timestamp(ts_utc)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return (ts + pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M PKT")


def _build_alert(
    rule_id: str,
    metric: str,
    severity: str,
    title: str,
    threshold: float,
    unit: str,
    peak_entry: dict[str, Any],
    triggered_entries: list[dict[str, Any]],
    action: str,
) -> dict[str, Any]:
    peak_val = float(peak_entry["predicted_value"])
    return {
        "rule_id": rule_id,
        "metric": metric,
        "severity": severity,
        "title": title,
        "threshold": threshold,
        "unit": unit,
        "peak_value": round(peak_val, 2),
        "peak_timestamp_utc": peak_entry["target_timestamp_utc"],
        "peak_time_pkt": _to_pkt_str(peak_entry["target_timestamp_utc"]),
        "hours_triggered": len(triggered_entries),
        "first_triggered_utc": triggered_entries[0]["target_timestamp_utc"],
        "last_triggered_utc": triggered_entries[-1]["target_timestamp_utc"],
        "recommended_action": action,
    }


def evaluate_deterministic_alerts(
    forecasts: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], str]:
    """Apply strict deterministic physical/EPA thresholds to 24h forecast curves."""
    alerts: list[dict[str, Any]] = []

    # 1. US-EPA AQI tiers
    aqi_rows = forecasts.get("aqi", [])
    if aqi_rows:
        peak = max(aqi_rows, key=lambda r: r["predicted_value"])
        val = float(peak["predicted_value"])
        tiers = [
            (
                301.0,
                "CRITICAL",
                "Hazardous Air Quality",
                "Avoid all outdoor exertion, keep windows sealed, and run HEPA filtration indoors.",
            ),
            (
                201.0,
                "HIGH",
                "Very Unhealthy Air Quality",
                "Cancel strenuous outdoor exercise, wear a fitted N95/KF94 mask outside, and limit ventilation.",
            ),
            (
                151.0,
                "MEDIUM",
                "Unhealthy Air Quality",
                "Limit prolonged outdoor activity and wear a mask during peak commute hours.",
            ),
            (
                101.0,
                "LOW",
                "Unhealthy for Sensitive Groups",
                "Sensitive individuals (asthma, elderly, children) should reduce prolonged outdoor exertion.",
            ),
        ]
        for thresh, sev, title, action in tiers:
            if val >= thresh:
                hits = [r for r in aqi_rows if float(r["predicted_value"]) >= thresh]
                alerts.append(
                    _build_alert(f"aqi_{sev.lower()}", "aqi", sev, title, thresh, "AQI", peak, hits, action)
                )
                break

    # 2. Temperature heat & cold risks
    temp_rows = forecasts.get("temp_c", [])
    if temp_rows:
        hot_peak = max(temp_rows, key=lambda r: r["predicted_value"])
        hot_val = float(hot_peak["predicted_value"])
        if hot_val >= 42.0:
            hits = [r for r in temp_rows if float(r["predicted_value"]) >= 42.0]
            alerts.append(
                _build_alert(
                    "temp_extreme_heat",
                    "temp_c",
                    "CRITICAL",
                    "Extreme Heat Risk",
                    42.0,
                    "°C",
                    hot_peak,
                    hits,
                    "Stay indoors during midday, hydrate continuously, and check on vulnerable family members.",
                )
            )
        elif hot_val >= 38.0:
            hits = [r for r in temp_rows if float(r["predicted_value"]) >= 38.0]
            alerts.append(
                _build_alert(
                    "temp_high_heat",
                    "temp_c",
                    "HIGH",
                    "Severe Heat Advisory",
                    38.0,
                    "°C",
                    hot_peak,
                    hits,
                    "Shift outdoor errands to early morning or evening and increase electrolyte intake.",
                )
            )

        cold_peak = min(temp_rows, key=lambda r: r["predicted_value"])
        cold_val = float(cold_peak["predicted_value"])
        if cold_val <= 2.0:
            hits = [r for r in temp_rows if float(r["predicted_value"]) <= 2.0]
            alerts.append(
                _build_alert(
                    "temp_frost_risk",
                    "temp_c",
                    "HIGH",
                    "Near-Freezing / Frost Risk",
                    2.0,
                    "°C",
                    cold_peak,
                    hits,
                    "Protect sensitive plants and pipes and dress in insulated layers overnight.",
                )
            )
        elif cold_val <= 5.0:
            hits = [r for r in temp_rows if float(r["predicted_value"]) <= 5.0]
            alerts.append(
                _build_alert(
                    "temp_cold_low",
                    "temp_c",
                    "MEDIUM",
                    "Cold Overnight Temperature",
                    5.0,
                    "°C",
                    cold_peak,
                    hits,
                    "Wear warm layered clothing during late-night and early-morning travel.",
                )
            )

    # 3. Precipitation & rain probability
    precip_rows = forecasts.get("precip_mm", [])
    rain_alert_fired = False
    if precip_rows:
        peak = max(precip_rows, key=lambda r: r["predicted_value"])
        val = float(peak["predicted_value"])
        if val >= 10.0:
            hits = [r for r in precip_rows if float(r["predicted_value"]) >= 10.0]
            alerts.append(
                _build_alert(
                    "precip_heavy",
                    "precip_mm",
                    "HIGH",
                    "Heavy Rain Warning",
                    10.0,
                    "mm",
                    peak,
                    hits,
                    "Plan for waterlogging, slower traffic, and poor visibility during peak rainfall.",
                )
            )
            rain_alert_fired = True
        elif val >= 2.0:
            hits = [r for r in precip_rows if float(r["predicted_value"]) >= 2.0]
            alerts.append(
                _build_alert(
                    "precip_moderate",
                    "precip_mm",
                    "MEDIUM",
                    "Moderate Rain Expected",
                    2.0,
                    "mm",
                    peak,
                    hits,
                    "Carry rain gear and allow extra commute time for wet roads.",
                )
            )
            rain_alert_fired = True

    rain_prob_rows = forecasts.get("is_raining", [])
    if rain_prob_rows and not rain_alert_fired:
        peak = max(rain_prob_rows, key=lambda r: r["predicted_value"])
        if float(peak["predicted_value"]) >= 0.65:
            hits = [r for r in rain_prob_rows if float(r["predicted_value"]) >= 0.65]
            alerts.append(
                _build_alert(
                    "rain_likely",
                    "is_raining",
                    "LOW",
                    "Elevated Rain Probability",
                    0.65,
                    "prob",
                    peak,
                    hits,
                    "Keep an umbrella handy and monitor radar before heading outdoors.",
                )
            )

    # 4. UV Index peak
    uv_rows = forecasts.get("uv_index", [])
    if uv_rows:
        peak = max(uv_rows, key=lambda r: r["predicted_value"])
        val = float(peak["predicted_value"])
        if val >= 11.0:
            hits = [r for r in uv_rows if float(r["predicted_value"]) >= 11.0]
            alerts.append(
                _build_alert(
                    "uv_extreme",
                    "uv_index",
                    "HIGH",
                    "Extreme UV Exposure",
                    11.0,
                    "UV",
                    peak,
                    hits,
                    "Avoid direct midday sun, use SPF 50+, sunglasses, and protective shade.",
                )
            )
        elif val >= 8.0:
            hits = [r for r in uv_rows if float(r["predicted_value"]) >= 8.0]
            alerts.append(
                _build_alert(
                    "uv_very_high",
                    "uv_index",
                    "MEDIUM",
                    "Very High UV Index",
                    8.0,
                    "UV",
                    peak,
                    hits,
                    "Apply broad-spectrum SPF 30+ and limit unprotected midday sun exposure.",
                )
            )

    # 5. Wind gusts
    wind_rows = forecasts.get("wind_speed_ms", [])
    if wind_rows:
        peak = max(wind_rows, key=lambda r: r["predicted_value"])
        val = float(peak["predicted_value"])
        if val >= 15.0:
            hits = [r for r in wind_rows if float(r["predicted_value"]) >= 15.0]
            alerts.append(
                _build_alert(
                    "wind_high",
                    "wind_speed_ms",
                    "HIGH",
                    "High Wind Warning",
                    15.0,
                    "m/s",
                    peak,
                    hits,
                    "Secure loose outdoor items and watch for airborne dust or fallen branches.",
                )
            )
        elif val >= 10.0:
            hits = [r for r in wind_rows if float(r["predicted_value"]) >= 10.0]
            alerts.append(
                _build_alert(
                    "wind_strong",
                    "wind_speed_ms",
                    "MEDIUM",
                    "Strong Wind Advisory",
                    10.0,
                    "m/s",
                    peak,
                    hits,
                    "Use caution on exposed roads, especially on two-wheelers.",
                )
            )

    # 6. Compound winter fog / smog-trap risk (high humidity + cool air)
    hum_rows = forecasts.get("humidity_pct", [])
    if hum_rows and temp_rows:
        temp_by_ts = {r["target_timestamp_utc"]: float(r["predicted_value"]) for r in temp_rows}
        fog_hits = [
            r
            for r in hum_rows
            if float(r["predicted_value"]) >= 90.0
            and temp_by_ts.get(r["target_timestamp_utc"], 99.0) <= 12.0
        ]
        if fog_hits:
            peak = max(fog_hits, key=lambda r: r["predicted_value"])
            alerts.append(
                _build_alert(
                    "fog_smog_trap",
                    "humidity_pct",
                    "MEDIUM",
                    "Dense Fog / Smog-Trap Risk",
                    90.0,
                    "%",
                    peak,
                    fog_hits,
                    "Expect reduced visibility overnight and early morning; use fog lights and avoid highway speed.",
                )
            )

    alerts.sort(key=lambda a: (-SEVERITY_RANK[a["severity"]], a["first_triggered_utc"]))
    overall = alerts[0]["severity"] if alerts else "NONE"
    return alerts, overall


def _build_deterministic_advisory(
    city: str,
    overall_severity: str,
    alerts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a guaranteed-accurate, hallucination-free fallback advisory."""
    if not alerts:
        return {
            "headline": f"{city}: No weather or air-quality alerts for the next 24 hours",
            "advisory_summary": (
                f"All forecasted metrics for {city} remain within standard safety thresholds "
                "across the next 24 hours. Continue routine outdoor plans while monitoring hourly updates."
            ),
            "top_actions": [
                "No special precautions triggered by current 24-hour forecasts.",
                "Check the next hourly update if planning late-night travel.",
            ],
        }

    top_alert = alerts[0]
    titles = ", ".join(a["title"] for a in alerts[:3])
    headline = f"{city} [{overall_severity}]: {top_alert['title']} (peak {top_alert['peak_value']} {top_alert['unit']})"
    summary = (
        f"{len(alerts)} alert rule(s) triggered over the next 24 hours: {titles}. "
        f"Highest priority is {top_alert['title']} peaking around {top_alert['peak_time_pkt']} "
        f"at {top_alert['peak_value']} {top_alert['unit']} ({top_alert['hours_triggered']}h window)."
    )
    actions = [a["recommended_action"] for a in alerts[:3]]
    return {
        "headline": headline,
        "advisory_summary": summary,
        "top_actions": actions,
    }


def _collect_allowed_numbers(
    alerts: list[dict[str, Any]],
    forecast_summary: dict[str, Any],
) -> set[float]:
    allowed = set(RULE_THRESHOLDS_REF)
    for a in alerts:
        allowed.add(float(a["peak_value"]))
        allowed.add(float(a["threshold"]))
        if a["unit"] == "m/s":
            allowed.add(float(a["peak_value"]) * 3.6)
        elif a["unit"] == "prob":
            allowed.add(float(a["peak_value"]) * 100.0)
    for metric, s in forecast_summary.items():
        for k in ("h1_value", "h24_value", "min_24h", "max_24h", "mean_24h"):
            if k in s and s[k] is not None:
                v = float(s[k])
                allowed.add(v)
                if metric == "wind_speed_ms":
                    allowed.add(v * 3.6)
                elif metric == "is_raining":
                    allowed.add(v * 100.0)
    return allowed


def validate_advisory_json(
    parsed: dict[str, Any],
    overall_severity: str,
    alerts: list[dict[str, Any]],
    forecast_summary: dict[str, Any],
) -> tuple[bool, str]:
    """Verify schema, severity honesty, and unit-tagged numeric grounding of Groq output."""
    headline = parsed.get("headline")
    summary = parsed.get("advisory_summary")
    actions = parsed.get("top_actions")

    if not isinstance(headline, str) or not headline.strip():
        return False, "missing_headline"
    if not isinstance(summary, str) or not summary.strip():
        return False, "missing_advisory_summary"
    if not isinstance(actions, list) or not actions or not all(isinstance(x, str) and x.strip() for x in actions):
        return False, "invalid_top_actions"

    combined_text = f"{headline} {summary} " + " ".join(actions)
    if overall_severity in ("NONE", "LOW") and _SEVERE_WORD_RE.search(combined_text):
        return False, "severity_inflation_detected"

    allowed = _collect_allowed_numbers(alerts, forecast_summary)
    for match in _METRIC_NUMBER_RE.finditer(combined_text):
        num_str = next((g for g in match.groups() if g is not None), None)
        if num_str is None:
            continue
        val = float(num_str)
        if not any(abs(val - ref) <= max(1.0, abs(ref) * 0.05) for ref in allowed):
            return False, f"ungrounded_number_{val}"

    return True, "passed"


def _synthesize_advisory_with_groq(
    config: AppConfig,
    city: str,
    overall_severity: str,
    alerts: list[dict[str, Any]],
    forecast_summary: dict[str, Any],
    disable_llm: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Call Groq strictly to phrase verified deterministic alerts; validate or fall back."""
    system_prompt = (
        "You are AgentWeather's concise safety advisory writer. "
        "ONLY cite numbers, thresholds, times, and severities present in the provided JSON facts. "
        "Never invent values or raise alert severity. "
        'Respond strictly with a JSON object containing keys: "headline" (string, <= 120 chars), '
        '"advisory_summary" (string, 2-3 clear sentences), and "top_actions" (list of 2-3 short strings).'
    )
    facts_payload = {
        "city": city,
        "overall_severity": overall_severity,
        "alerts_triggered": alerts,
        "forecast_summary_24h": forecast_summary,
    }
    user_prompt = f"Write the 24-hour alert advisory strictly from these facts:\n{json.dumps(facts_payload, indent=2)}"

    llm_res = call_groq_json(
        config=config,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=1200,
        disable_llm=disable_llm,
    )

    if not llm_res.used_fallback and llm_res.parsed_json is not None:
        is_valid, reason = validate_advisory_json(
            llm_res.parsed_json,
            overall_severity,
            alerts,
            forecast_summary,
        )
        if is_valid:
            advisory = {
                "headline": llm_res.parsed_json["headline"].strip(),
                "advisory_summary": llm_res.parsed_json["advisory_summary"].strip(),
                "top_actions": [x.strip() for x in llm_res.parsed_json["top_actions"][:3]],
                "source": "groq",
                "validation_status": "passed",
                "model_name": llm_res.model_name,
            }
            return advisory, llm_res

        logger.warning("Groq advisory failed grounding check (%s); using deterministic fallback.", reason)
        llm_res.used_fallback = True
        llm_res.status = f"fallback_validation_{reason}"
        llm_res.error_message = f"Rejected by grounding guard: {reason}"[:300]

    fallback = _build_deterministic_advisory(city, overall_severity, alerts)
    fallback.update(
        {
            "source": "deterministic_fallback",
            "validation_status": llm_res.status,
            "model_name": llm_res.model_name,
        }
    )
    return fallback, llm_res


def make_alert_agent_node(config: AppConfig, disable_llm: bool = False):
    """Factory returning LangGraph Node 2 (Alert Agent) bound to AppConfig."""

    def alert_agent_node(state: AgentWeatherState) -> dict[str, Any]:
        node_errors: list[str] = []
        forecasts = state.get("forecasts") or {}
        if not forecasts:
            raise ValueError("state['forecasts'] is empty; run Forecast Agent before Alert Agent.")

        city = state.get("city") or config.city_name
        issued_at_utc = state.get("issued_at_utc") or datetime.now(timezone.utc).isoformat()
        run_id = state.get("run_id") or f"run_{pd.Timestamp(issued_at_utc).strftime('%Y%m%d%H')}"
        dry_run = bool(state.get("dry_run", False))
        forecast_summary = state.get("forecast_summary") or {}

        alerts, overall_severity = evaluate_deterministic_alerts(forecasts)
        advisory, llm_res = _synthesize_advisory_with_groq(
            config=config,
            city=city,
            overall_severity=overall_severity,
            alerts=alerts,
            forecast_summary=forecast_summary,
            disable_llm=disable_llm,
        )

        if llm_res.used_fallback and llm_res.status != "fallback_disabled":
            node_errors.append(f"Alert Agent LLM fallback triggered ({llm_res.status}): {llm_res.error_message}")

        log_row = build_agent_call_log_row(llm_res, run_id=run_id, city=city, node_name=NODE_NAME)
        if not dry_run:
            upsert_agent_call_logs(config, pd.DataFrame([log_row]), wait_for_job=True)
        else:
            logger.info("DRY RUN: skipped agent_call_logs_fg write (status=%s).", llm_res.status)

        snapshot = {
            "run_id": run_id,
            "city": city,
            "issued_at_utc": issued_at_utc,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run,
            "alert_severity": overall_severity,
            "alert_count": len(alerts),
            "alerts": alerts,
            "advisory": advisory,
            "llm_telemetry": log_row,
        }
        ALERT_SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        ALERT_SNAPSHOT_FILE.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        logger.info(
            "Saved alert snapshot (%s, %d alert(s), source=%s) to %s",
            overall_severity,
            len(alerts),
            advisory["source"],
            ALERT_SNAPSHOT_FILE.as_posix(),
        )

        return {
            "alerts": alerts,
            "alert_severity": overall_severity,
            "llm_model_used": llm_res.model_name,
            "errors": node_errors,
        }

    return alert_agent_node


def run_alert_graph(
    dry_run: bool = False,
    disable_llm: bool = False,
    chain_forecast: bool = False,
) -> AgentWeatherState:
    """Run Node 2 standalone (from latest_forecast.json) or chained behind Node 1."""
    cfg = load_config(require_db=False)
    builder = StateGraph(AgentWeatherState)

    if chain_forecast:
        builder.add_node("forecast_agent", make_forecast_agent_node(cfg))
        builder.add_node("alert_agent", make_alert_agent_node(cfg, disable_llm=disable_llm))
        builder.add_edge(START, "forecast_agent")
        builder.add_edge("forecast_agent", "alert_agent")
        builder.add_edge("alert_agent", END)
        initial_state: AgentWeatherState = {
            "city": cfg.city_name,
            "dry_run": dry_run,
            "errors": [],
        }
    else:
        if not FORECAST_SNAPSHOT_FILE.exists():
            raise FileNotFoundError(
                f"Missing '{FORECAST_SNAPSHOT_FILE.as_posix()}'. Run `python -m src.agents.forecast_node` "
                "or pass `--chain-forecast`."
            )
        snap = json.loads(FORECAST_SNAPSHOT_FILE.read_text(encoding="utf-8"))
        builder.add_node("alert_agent", make_alert_agent_node(cfg, disable_llm=disable_llm))
        builder.add_edge(START, "alert_agent")
        builder.add_edge("alert_agent", END)
        initial_state = {
            "run_id": snap["run_id"],
            "city": snap["city"],
            "issued_at_utc": snap["issued_at_utc"],
            "dry_run": dry_run,
            "forecasts": snap["forecasts"],
            "forecast_summary": snap["summary"],
            "errors": [],
        }

    graph = builder.compile()
    return graph.invoke(initial_state)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgentWeather LangGraph Node 2 (Alert Agent).")
    parser.add_argument("--dry-run", action="store_true", help="Skip Hopsworks writes while saving local JSON snapshot.")
    parser.add_argument("--no-llm", action="store_true", help="Bypass Groq and test deterministic fallback advisory.")
    parser.add_argument("--chain-forecast", action="store_true", help="Chain Node 1 (Forecast) -> Node 2 (Alert) live.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    state_out = run_alert_graph(
        dry_run=args.dry_run,
        disable_llm=args.no_llm,
        chain_forecast=args.chain_forecast,
    )
    snap = json.loads(ALERT_SNAPSHOT_FILE.read_text(encoding="utf-8"))
    adv = snap["advisory"]
    tel = snap["llm_telemetry"]

    print(f"\n--- LangGraph Node 2: Alert Agent ({'DRY RUN' if args.dry_run else 'LIVE TELEMETRY WRITE'}) ---")
    print(f"City: {state_out['city']} | Severity: {state_out['alert_severity']} | Alerts: {len(state_out['alerts'])}")
    print(f"Source: {adv['source']} | Status: {tel['status']} | Latency: {tel['latency_ms']:.1f} ms | Tokens: {tel['total_tokens']}\n")
    print(f"Headline: {adv['headline']}")
    print(f"Summary : {adv['advisory_summary']}")
    print("Actions :")
    for act in adv["top_actions"]:
        print(f"  - {act}")
    if state_out["alerts"]:
        print("\nTriggered Rules:")
        for a in state_out["alerts"]:
            print(
                f"  [{a['severity']:<8}] {a['title']} | peak={a['peak_value']} {a['unit']} "
                f"@ {a['peak_time_pkt']} ({a['hours_triggered']}h)"
            )