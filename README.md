# AgentWeather: Automated 24-Hour Weather & Air Quality Forecasting System

An end-to-end automated machine learning and agentic AI pipeline that ingests multi-source hourly weather and air-quality observations, engineers time-series features, trains and evaluates multiple model families against a naive persistence baseline, and orchestrates forecasting, hazard alerts, news-style weather briefings, and drift monitoring via LangGraph.

## Target Metrics (24-Hour Horizon)

- Air Quality Index (AQI)
- Temperature (°C)
- Precipitation (mm & rain probability)
- Humidity (%)
- UV Index
- Wind (speed & direction)

## Setup

1. Clone the repository and create a Python 3.11 virtual environment:
   `python -m venv .venv`
2. Activate it (Windows Git Bash): `source .venv/Scripts/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and populate your API keys and database credentials.