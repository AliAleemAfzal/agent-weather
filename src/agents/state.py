"""Shared TypedDict state flowing across AgentWeather's 4-node LangGraph workflow."""

import operator
from typing import Annotated, Any, TypedDict


class AgentWeatherState(TypedDict, total=False):
    """Unified graph state for Forecast, Alert, Report, and Drift agents."""

    # Execution metadata
    run_id: str
    city: str
    issued_at_utc: str
    dry_run: bool

    # Node 1: Forecast Agent outputs (Day 14)
    forecasts: dict[str, list[dict[str, Any]]]
    forecast_summary: dict[str, Any]
    ledger_rows_written: int

    # Node 2: Alert Agent outputs (Day 15)
    alerts: list[dict[str, Any]]
    alert_severity: str

    # Node 3: Weather Report Agent outputs (Day 16)
    weather_report: dict[str, Any]
    llm_model_used: str

    # Node 4: Drift Agent outputs (Day 17)
    drift_status: dict[str, Any]
    retrain_triggered: bool

    # Accumulated non-fatal warnings/errors across nodes
    errors: Annotated[list[str], operator.add]