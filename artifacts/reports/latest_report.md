# Lahore Very Unhealthy Air Quality Forecast – High Alert Through Dec 25

**City:** Lahore | **Issued:** 2026-12-24 19:00 PKT | **Alert Severity:** `HIGH` | **Source:** `groq` (`passed`)

## Executive Summary
Current AQI is 249 (Very Unhealthy) with humidity 94% and temperature 13.99 °C. Forecasts show AQI remaining above the 201 AQI threshold, peaking at 269.4 by 18:00 PKT on Dec 25, maintaining a HIGH severity. Residents should limit outdoor activity.

## 24-Hour Forecast Snapshot (Verified Python Output)
| Metric | h+1 | h+24 | Min 24h | Max 24h | Mean 24h | Champion |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| AQI (US-EPA) (AQI) | 166.87 | 198.93 | 166.87 | 269.40 | 226.17 | `sarimax` v1 |
| Temperature (°C) | 17.18 | 16.87 | 16.37 | 22.47 | 18.18 | `random_forest` v1 |
| Precipitation (mm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `ridge` v1 |
| Rain Prob (prob) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `ridge` v1 |
| Humidity (%) | 79.65 | 83.51 | 61.34 | 83.51 | 77.25 | `random_forest` v1 |
| UV Index (UV) | 0.28 | 0.06 | 0.06 | 1.39 | 0.36 | `sarimax` v1 |
| Wind Speed (m/s) | 1.22 | 1.37 | 1.13 | 1.69 | 1.23 | `random_forest` v1 |
| Wind Dir (°) | 51.46 | 138.12 | 51.46 | 149.90 | 129.95 | `sarimax` v1 |

## Commute Outlook (PKT)
Morning commute (07‑10 PKT) AQI will stay between 237.64 and 249.17 (mean 244.24) with temperatures near 17.09 °C. Evening commute (17‑20 PKT) AQI will range 166.87‑269.4 (mean 225.49) and temperatures around 17.64 °C.

## Health & Safety Guidance
Cancel strenuous outdoor exercise, wear a fitted N95/KF94 mask when outside, and limit ventilation as advised.

## What Drives the Forecast (SHAP Provenance)
SHAP analysis (surrogate TreeExplainer using Random Forest) shows current AQI (value 159) and PM2.5 (value 85.2) are the top contributors to the high forecasted AQI.

## Key Takeaways
* AQI stays Very Unhealthy all day
* Peak AQI 269.4 at 18:00 PKT
* Use N95/KF94 masks outdoors

## Triggered Alert Rules
* **[HIGH] Very Unhealthy Air Quality** — peak `269.4 AQI` around 2026-12-25 18:00 PKT (17h)
