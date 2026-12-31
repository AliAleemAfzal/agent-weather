# Lahore: Very Unhealthy Air Quality (AQI ≈ 250) – High Alert Through Tonight

**City:** Lahore | **Issued:** 2026-12-24 19:00 PKT | **Alert Severity:** `HIGH` | **Source:** `groq` (`passed`)

## Executive Summary
Current AQI is 249 (PM2.5 249) with humidity 94% and temperature 13.99 °C. Forecast shows AQI remaining above the 201 AQI threshold, ranging from 166.874 to 269.3955, with temperatures near 17 °C. A HIGH‑severity alert advises cancelling strenuous outdoor activity and using N95/KF94 masks.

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
Morning (07‑10 PKT): AQI 244.24 (range 237.64‑249.17), temperature ~17 °C, humidity ~81 %, wind ~1.42 m/s. Evening (17‑20 PKT): AQI 225.49 (range 166.87‑269.4), temperature ~17.6 °C, humidity ~80 %, wind ~1.27 m/s.

## Health & Safety Guidance
Cancel strenuous outdoor exercise, wear a fitted N95/KF94 mask when outside, and limit ventilation.

## What Drives the Forecast (SHAP Provenance)
The surrogate TreeExplainer (Random Forest) for the SARIMAX AQI model attributes the high AQI mainly to current AQI (shap 10.1023) and PM2.5 (shap 7.84) levels, driving the forecast toward the observed peak of 269.4.

## Key Takeaways
* AQI stays well above 200 all day
* Morning commute faces near‑peak AQI
* Use N95/KF94 masks and avoid heavy outdoor activity

## Triggered Alert Rules
* **[HIGH] Very Unhealthy Air Quality** — peak `269.4 AQI` around 2026-12-25 18:00 PKT (17h)
