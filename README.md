# PRAVAHA — Predictive Grid Forecasting & Balancing Intelligence

<p align="center">
  <img src="https://img.shields.io/badge/Odisha_Energy_Hackathon-2027_Stage_2-F47C20?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Problem_01-Grid_Demand_Forecasting-101820?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/FastAPI-Inference_API-26968A?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> **Odisha Energy Innovation Hackathon 2027 · Stage 2 Final Submission**  
> **Problem Statement 1:** Energy Demand Forecasting for Grid Balancing  
> **Organised by:** PanIIT Alumni India · **Powered by:** Government of Odisha & Tata Power

---

## Overview

**PRAVAHA** is a modular, locally hosted electricity demand forecasting and decision-support platform designed for Odisha power distribution utilities (**TPCODL, TPWODL, TPNODL, TPSODL**) and SLDC planning teams.

Distribution utilities schedule power across 96 fifteen-minute blocks every day, where demand forecast errors trigger Deviation Settlement Mechanism (DSM) penalties, costly short-term balancing purchases, or peak load shedding. PRAVAHA is architected to:

- Process masked 11 kV feeder-level load survey records (`Int-kWh-I`) and hierarchy mappings (`feeder_master`) strictly on local/on-prem hardware.
- Combine historical load lags, calendar intelligence, and electrical measurements into fast gradient-boosted forecasting pipelines.
- Support feeder-to-circle hierarchical visibility, anomaly/outage awareness, explainable forecast insights, and human-in-the-loop schedule review.
- Keep all confidential DISCOM data completely isolated from version control and external cloud services.

---

## Repository Structure

Per Stage 2 submission guidelines (**code only, one folder per problem, zero confidential data**):

```text
pravaha-energy-intelligence/
├── .gitignore                        # Blocks all raw datasets, CSV/Parquet files, and trained weights
├── LICENSE                           # MIT License
├── README.md                         # Project documentation & compliance declarations
└── problem-01/                       # Problem 1: Energy Demand Forecasting for Grid Balancing
    ├── api.py                        # FastAPI inference service & live console routes
    ├── main.py                       # CLI training & forecasting entry point
    ├── generate_synthetic_data_full.py # NDA-safe synthetic data generator for local testing
    ├── requirements.txt              # Python dependencies
    ├── Dockerfile                    # Container build definition
    ├── docker-compose.yml            # Local service orchestration
    ├── configs/                      # Model and logging configurations
    ├── src/                          # Data loading, preprocessing, features, models, metrics, viz
    ├── static/ & demo/               # Interactive browser console UI
    ├── scripts/                      # Environment setup, training, and inference scripts
    ├── notebooks/                    # Exploratory analysis and experiment notebooks
    └── tests/                        # Unit tests for data, preprocessing, features, and models
