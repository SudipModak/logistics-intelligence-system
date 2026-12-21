# Logistics Intelligence System — Dynamic SLA Breach & RTO Prevention Engine

[![Logistics Intelligence CI](https://github.com/SudipModak/logistics-intelligence-system/actions/workflows/ci.yml/badge.svg)](https://github.com/SudipModak/logistics-intelligence-system/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Kafka & Airflow](https://img.shields.io/badge/Streaming-Kafka%20%2B%20Airflow-6366F1)

An end-to-end, leakage-safe **Data Science, Explainability, Streaming & MLOps** platform that scores shipments **at pre-dispatch ($T_0$)** for **SLA Breach** and **Return-to-Origin (RTO)** risk, explains each score with SHAP reason codes, prioritizes an INR expected-loss action queue, and continuously refreshes via **Airflow → Kafka → FastAPI FIFO → Streamlit Control Tower**.

---

## Executive Summary

- **Business Problem:** Post-mortem logistics dashboards only report delays and RTO losses *after* money is already burned. Operations teams need a pre-dispatch ($T_0$) early-warning queue ranked by avoidable ₹ loss.
- **Two Separate Calibrated Targets:**
  - **SLA Breach (`33.84%` baseline on `94,125` delivered orders):** `HistGradientBoostingClassifier` (`0.6552` ROC-AUC | `0.5153` PR-AUC | `61.88%` Precision@Top-10% | `0.2077` Brier on unseen Holdout Test `2026-10..11`).
  - **RTO Risk (`3.61%` baseline on `97,653` delivered + returned orders):** `LogisticRegression` (`0.6428` ROC-AUC | `0.0576` PR-AUC | `16.79%` Recall@Top-10% | `0.0343` Brier on unseen Holdout Test `2026-10..11`).
- **Financial Unit Economics:** An SLA breach adds **`+₹42.06`** net incremental loss, while an RTO adds **`+₹226.29`** net incremental loss (`₹436.93` burn — **~5.4x** more expensive than an SLA miss).
- **Counterfactual ROI Breakthrough:** Across `15,549` unseen Holdout orders, automated low-cost nudges (`₹3/order`) on `Critical + High` shipments achieve a **`9.56%` break-even capture rate** and deliver **`+57.0%` to `+266.2%` ROI** (`+₹4,350` to `+₹20,335` net savings at `15%–35%` capture), outperforming blanket `₹10/order` manual outreach (`31.86%` break-even).

---

## Control Tower UI Showcase

| Live Overview (`FastAPI Live` + IST Sync) | Key Risk Drivers & Cost Breakdown |
| :---: | :---: |
| ![Control Tower Overview](docs/images/control_tower_overview.png) | ![Drivers and Costs](docs/images/control_tower_drivers.png) |

---

## End-to-End Architecture

```mermaid
flowchart LR
    subgraph Batch_ML [Batch Training & Governance]
        A[7 Relational CSVs<br/>100k Orders] --> B[Data Validator &<br/>Mature Cohort Split]
        B --> C[Point-in-Time T0<br/>32 Features]
        C --> D[MLflow + Calibration<br/>SLA HistGB & RTO LogReg]
        D --> E[SHAP Explainability &<br/>Cost Decision Engine]
        D --> M[Evidently Drift Report<br/>34 Columns]
        D --> S[(AWS S3<br/>boto3 Sync)]
    end

    subgraph Streaming_Serving [Real-Time Streaming & Product UI]
        AF[Airflow DAG<br/>Every 5 Min] --> FK[Schema-Constrained<br/>Faker T0 Orders]
        FK --> KP[Kafka Producer]
        KP --> KB[(Apache Kafka KRaft<br/>shipments.live)]
        KB --> KC[Kafka Consumer<br/>Micro-Batch]
        KC -->|POST /queue/ingest| API[FastAPI Backend<br/>FIFO Rolling Queue]
        E --> API
        API -->|GET /queue & POST /predict| UI[Streamlit Control Tower<br/>Auto-Refresh + Simulator]
    end
```

---

## Model Benchmarks & Leakage Discipline

### Strict $T_0$ Leakage Prevention
- **Prediction Cutoff:** Strictly `shipment_date` ($T_0$, pre-dispatch). Post-outcome tables (`delivery_attempts`, `shipment_financials`, `shipment_outcomes` outcome timestamps) are blocked via `configs/config.yaml` (`leakage.forbidden_t0_columns`).
- **Point-in-Time History:** Carrier delay rates, customer prior RTO counts (`rto_datetime < T0`), and same-day hub congestion strictly exclude future observations.
- **Temporal Splits (No Random Shuffling):** Mature cutoff `<= 2026-11` (`Train <= 2026-06`, `Val = 2026-07..09`, `Holdout Test = 2026-10..11`). December `2026-12` (`1,231` open orders) is reserved exclusively for live queue scoring.

### Holdout Test Metrics (`2026-10..11`)

| Target | Calibrated Winner | ROC-AUC | PR-AUC | Top-10% Metric | Brier Score | Test Rows |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SLA Breach** | `HistGradientBoostingClassifier` | `0.6552` | `0.5153` | `61.88%` Precision@10% | `0.2077` | `14,989` |
| **RTO Risk** | `LogisticRegression` | `0.6428` | `0.0576` | `16.79%` Recall@10% | `0.0343` | `15,549` |

---

## Counterfactual Business Impact (Holdout Test `n = 15,549`)

Evaluated on `2,546` (`16.37%`) `Critical + High` flagged Holdout shipments containing `1,190` actual SLA breaches and `132` actual RTOs (**`₹79,921.68` preventable loss exposure**):

| Operating Policy | Cost / Order | Total Spend | Break-Even Save Rate | Net Savings @ 15% | Net Savings @ 25% | Net Savings @ 35% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Automated Nudge (`Critical + High`)** | **₹3.00** | **₹7,638** | **9.56%** | **+₹4,350 (`+57.0%`)** | **+₹12,342 (`+161.6%`)** | **+₹20,335 (`+266.2%`)** |
| **Manual Outreach (`Critical + High`)** | ₹10.00 | ₹25,460 | 31.86% | -₹13,472 (`-52.9%`) | -₹5,480 (`-21.5%`) | +₹2,513 (`+9.9%`) |
| **Manual Outreach (`Critical` Only)** | ₹10.00 | ₹1,970 | 29.57% | -₹971 (`-49.3%`) | -₹304 (`-15.4%`) | +₹362 (`+18.4%`) |

> **Transparency Note:** Counterfactual scenarios model pre-pilot sensitivity using verified Holdout failure counts and historical net cost deltas (`+₹42.06` SLA / `+₹226.29` RTO). True operational lift requires a randomized Control vs. Treatment A/B pilot.

---

## MLOps, Monitoring, Cloud & Streaming

- **Drift Monitoring (`src/monitoring/drift.py`):** Evidently `0.7.23` checks `34` columns (`32` features + `p_sla`, `p_rto`) comparing Holdout Test (`14,989` rows) vs. Open Cohort (`1,231` rows): `14/34` columns shifted (`41.18%`), `dataset_drift_detected: false` (saved in `reports/drift_summary.json` & HTML report).
- **CI/CD (`.github/workflows/ci.yml`):** Automated `compileall` + **`25/25 pytest`** suite runs on every push (`tests/test_{api,cloud,data_pipeline,explainability,features,models,monitoring,roi,streaming}.py`).
- **Docker & Streaming Stack (`docker-compose.yml`):**
  - `api` (`FastAPI :8000` — `/health`, `/predict`, `/queue`, FIFO `/queue/ingest`)
  - `ui` (`Streamlit :8501` — DagsHub-dark Control Tower with IST sync & 5-min auto-refresh)
  - `kafka` (`apache/kafka:3.9.0` KRaft single-broker) & `consumer` (`src/streaming/kafka_consumer.py`)
  - `airflow` (`apache/airflow:2.10.4` `*/5 * * * *` DAG `logistics_streaming_pipeline` triggering `src/streaming/simulator.py`)
- **AWS Cloud Integration (`src/cloud/s3_sync.py`):** `boto3` S3 artifact/data sync designed with `IAM` least-privilege access, `ECR` container registry, and `EC2` compose hosting.

---

## Limitations & Next Production Hardening

1. **Synthetic Dataset:** All 7 raw CSVs and Faker stream batches are synthetic simulations; ROC-AUC (`~0.65`) reflects realistic pre-dispatch uncertainty when post-dispatch leakage is strictly removed.
2. **In-Memory Rolling Queue:** FastAPI holds the `1,231`-order FIFO buffer in `app.state.queue_df` for fast demos; production scale would back this with Redis or PostgreSQL.
3. **Controlled Pilot Measurement:** Before full rollout, measure real capture rates via randomized A/B holdout groups (`Control Tower` vs. business-as-usual) tracking actual penalty & RTO reduction.

---

## Repository Structure

```text
logistics-intelligence-system/
├── .github/workflows/ci.yml          # GitHub Actions CI (compileall + pytest)
├── .streamlit/config.toml            # DagsHub-inspired dark Streamlit theme
├── configs/config.yaml               # Paths, mature cutoff, leakage guard, INR costs
├── docs/
│   ├── data_dictionary.md            # 7-table schema, PK/FK & T0 availability
│   ├── Project_Code_Sequence_Guide.pdf
│   └── images/                       # Control Tower UI screenshots
├── notebooks/01_eda_foundation.ipynb # Integrity gates, signal hunt & cost matrix
├── reports/
│   ├── eda_insights.md
│   ├── drift_summary.json
│   └── roi_summary.json
├── src/
│   ├── api/app.py                    # FastAPI (/health, /predict, /queue, /queue/ingest)
│   ├── cloud/s3_sync.py              # AWS S3 upload/download sync via boto3
│   ├── dags/logistics_streaming_dag.py # 5-min Airflow DAG -> Kafka
│   ├── data/                         # loader.py, validator.py, cohort.py
│   ├── explainability/               # reason_codes.py (SHAP), decision_engine.py
│   ├── features/                     # static_features.py, historical_features.py, pipeline.py
│   ├── models/                       # baseline.py, metrics.py, train.py, finalize.py, roi_analysis.py
│   ├── monitoring/drift.py           # Evidently data & prediction drift report
│   ├── streaming/                    # simulator.py, kafka_producer.py, kafka_consumer.py
│   ├── ui/                           # dashboard.py, data_service.py, charts.py, styles.py
│   └── utils/logger.py
├── tests/                            # 25 automated tests across 9 test modules
├── Dockerfile
├── docker-compose.yml                # 5-service stack (api, ui, kafka, consumer, airflow)
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Run Automated Tests (`25/25`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Run Locally (FastAPI + Streamlit)
```powershell
# Terminal 1 — FastAPI backend
.\.venv\Scripts\uvicorn.exe src.api.app:app --reload

# Terminal 2 — Streamlit Control Tower
.\.venv\Scripts\streamlit.exe run src/ui/dashboard.py
```

### 3. Run Full 5-Service Streaming Stack (Docker Compose)
```powershell
docker compose up -d
# Airflow UI: http://localhost:8080 | Streamlit UI: http://localhost:8501 | FastAPI Docs: http://localhost:8000/docs
```

### 4. Re-Run Drift & ROI Analysis
```powershell
.\.venv\Scripts\python.exe -m src.monitoring.drift
.\.venv\Scripts\python.exe -m src.models.roi_analysis
```
