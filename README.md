# WattCurve

<p align="center">
  <img src="https://img.shields.io/badge/XGBoost-forecasting-FF6600?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-inference-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">
  <strong>Hourly energy consumption forecasting for utilities. XGBoost on 10 years of weather + demand data</strong><br/>
  Grid operator ready · MAPE-optimized · live FastAPI console with one-click retraining · European energy market focus
</p>

<p align="center">
  <img src="assets/banner.svg" alt="WattCurve Banner" width="800"/>
</p>

> Hourly energy consumption forecasting for utilities and grid operators, powered by an XGBoost model trained on 10 years of consumption and weather data.

## Live Demo

**Live:** [https://wattcurve-demo.vercel.app](https://wattcurve-demo.vercel.app)

## Screenshots

<table align="center">
  <tr>
    <td align="center" width="33%">
      <img src="assets/screenshots/dashboard-top.png" alt="WattCurve live console" width="260"/>
      <br/><sub>Live console: real KPIs and charts</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/forecast-result.png" alt="Live forecast result with insights" width="260"/>
      <br/><sub>Forecast: real prediction + insights</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/accuracy-chart.png" alt="Predicted vs actual chart with hover tooltip" width="260"/>
      <br/><sub>Predicted vs actual, live, hoverable</sub>
    </td>
  </tr>
</table>

## Overview

WattCurve predicts hourly energy consumption (in MWh) from historical
consumption patterns and outdoor temperature. European utilities (Stadtwerke,
TSOs/DSOs) need accurate short-term load forecasts to balance generation with
demand, reduce balancing-market penalties, and integrate renewable energy
sources more efficiently. This project demonstrates a complete, containerized
forecasting pipeline with a live console served directly by the API, no
separate frontend build, no simulated numbers.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="WattCurve Architecture" width="650"/>
</p>

## Tech Stack

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.10 | Core language |
| XGBoost | 3.x | Gradient-boosted regression model |
| FastAPI + Uvicorn | latest | Inference API and live console serving |
| pandas / numpy | latest | Data processing & feature engineering |
| scikit-learn | 1.7 | Metrics & utilities |
| Docker / Docker Compose | — | Containerized deployment |

## Quick Start

```bash
git clone https://github.com/Hamilas/WattCurve
cd WattCurve
cp .env.example .env
docker compose up
```

Open http://localhost:8519

## Features

- Interactive historical consumption charts with date-range filtering, real data from `/historical`
- Average consumption by hour-of-day and day-of-week, real aggregation from `/aggregate`
- On-demand hourly forecasts using the live trained XGBoost model via `/predict`
- One-click model retraining (`/retrain`), retrains on the current dataset and hot-swaps the model in-process, no restart required
- Automatic insights (temperature effect, peak hours, recent trend) computed from the actual prediction inputs
- Live model performance panel (RMSE / MAE / MAPE on a 30-day holdout), computed on every page load
- Input validation and structured logging
- Fully containerized with Docker Compose

## Results

- Holdout evaluation (last 720 hours / 30 days of data, computed at runtime):
  - RMSE ≈ 4.75 MWh
  - MAE ≈ 3.80 MWh
  - MAPE ≈ 6.95%
- Trained on 91,000+ hourly records spanning 2015–2025

## European Market Use Cases

- **Stadtwerke (municipal utilities)** (e.g. Stadtwerke Bonn, Stadtwerke München): use hourly load forecasts to plan generation purchases and reduce balancing costs
- **Transmission/Distribution System Operators** (e.g. Amprion, 50Hertz, TenneT): rely on demand forecasting to balance the grid and integrate wind/solar generation
- **Energy trading desks**: short-term load forecasts feed into day-ahead market bidding strategies

## Author

**Rayen Lassoued**
[github.com/Hamilas](https://github.com/Hamilas) | [LinkedIn](https://www.linkedin.com/in/lassoued-rayen/)

## License

MIT
