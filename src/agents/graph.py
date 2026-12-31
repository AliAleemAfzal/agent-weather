"""Unified 4-node LangGraph orchestrator: Forecast -> Alert -> Report -> Drift."""

import argparse
import logging

from langgraph.graph import END, START, StateGraph

from src.agents.alert_node import make_alert_agent_node
from src.agents.drift_node import make_drift_agent_node
from src.agents.forecast_node import make_forecast_agent_node
from src.agents.report_node import make_report_agent_node
from src.agents.state import AgentWeatherState
from src.config import AppConfig, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def build_agentweather_graph(
    config: AppConfig,
    disable_llm: bool = False,
    allow_retrain: bool = False,
    force_retrain: bool = False,
):
    """Compile the full 4-node AgentWeather StateGraph."""
    builder = StateGraph(AgentWeatherState)
    builder.add_node("forecast_agent", make_forecast_agent_node(config))
    builder.add_node("alert_agent", make_alert_agent_node(config, disable_llm=disable_llm))
    builder.add_node("report_agent", make_report_agent_node(config, disable_llm=disable_llm))
    builder.add_node(
        "drift_agent",
        make_drift_agent_node(config, allow_retrain=allow_retrain, force_retrain=force_retrain),
    )

    builder.add_edge(START, "forecast_agent")
    builder.add_edge("forecast_agent", "alert_agent")
    builder.add_edge("alert_agent", "report_agent")
    builder.add_edge("report_agent", "drift_agent")
    builder.add_edge("drift_agent", END)
    return builder.compile()


def run_full_agent_graph(
    dry_run: bool = False,
    disable_llm: bool = False,
    allow_retrain: bool = False,
    force_retrain: bool = False,
) -> AgentWeatherState:
    """Execute all 4 LangGraph nodes sequentially over shared AgentWeatherState."""
    cfg = load_config(require_db=False)
    graph = build_agentweather_graph(
        cfg,
        disable_llm=disable_llm,
        allow_retrain=allow_retrain,
        force_retrain=force_retrain,
    )
    initial_state: AgentWeatherState = {
        "city": cfg.city_name,
        "dry_run": dry_run,
        "errors": [],
    }
    return graph.invoke(initial_state)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full 4-node AgentWeather LangGraph workflow.")
    parser.add_argument("--dry-run", action="store_true", help="Run all 4 nodes without writing to Hopsworks.")
    parser.add_argument("--no-llm", action="store_true", help="Bypass Groq and use deterministic fallback templates.")
    parser.add_argument("--allow-retrain", action="store_true", help="Allow Drift Agent to retrain outside cooldown.")
    parser.add_argument("--force-retrain", action="store_true", help="Bypass cooldown and retrain immediately.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    out = run_full_agent_graph(
        dry_run=args.dry_run,
        disable_llm=args.no_llm,
        allow_retrain=args.allow_retrain,
        force_retrain=args.force_retrain,
    )
    drift = out.get("drift_status") or {}
    report = out.get("weather_report") or {}

    print(f"\n=== AgentWeather 4-Node Graph Complete ({'DRY RUN' if args.dry_run else 'LIVE'}) ===")
    print(f"Run ID        : {out.get('run_id')} | City: {out.get('city')} | Issued: {out.get('issued_at_utc')}")
    print(f"1. Forecast   : {out.get('ledger_rows_written', 0)} ledger row(s) written")
    print(f"2. Alert      : severity={out.get('alert_severity')} | rules={len(out.get('alerts') or [])}")
    print(f"3. Report     : source={report.get('source')} | title={report.get('executive_title')}")
    print(
        f"4. Drift      : status={drift.get('overall_status')} | max_psi={drift.get('max_psi')} | "
        f"retrain={drift.get('retrain_action')}"
    )
    if out.get("errors"):
        print(f"\nWarnings/Errors ({len(out['errors'])}):")
        for err in out["errors"]:
            print(f"  - {err}")