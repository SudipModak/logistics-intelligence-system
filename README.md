# Logistics Intelligence System (SLA Breach & RTO Prevention Engine)

An end-to-end, leakage-safe Machine Learning & MLOps platform for **pre-dispatch ($T_0$) SLA breach prediction**, **Return-to-Origin (RTO) risk forecasting**, explainable operational queues, and cost-aware intervention prioritization.

---

## Project Architecture & Current Progress

| Phase | Scope | Status |
| :--- | :--- | :---: |
| **0–2. Data Contract & Engineering** | `configs/config.yaml`, `docs/data_dictionary.md`, `src/data/` (`loader`, `validator`, `cohort`), `src/utils/logger.py` | ✅ Complete |
| **3. Exploratory Data Analysis** | `notebooks/01_eda_foundation.ipynb`, `reports/eda_insights.md`, Financial Cost Matrix (`+₹42.06` SLA / `+₹226.29` RTO) | ✅ Complete |
| **4. Point-in-Time Features** | `src/features/` (`static_features.py`, `historical_features.py`, `pipeline.py` — 32 leakage-free $T_0$ features + chronological split) | ✅ Complete |
| **5. Two-Model ML & Calibration** | `src/models/` (`metrics.py`, `baseline.py`, `train.py` with MLflow, `finalize.py` with `FrozenEstimator` calibration & Holdout Test) | ✅ Complete |
| **6. Explainability & Decision Engine** | Reason codes, Expected Avoidable Loss, validation thresholds, and Control Tower action queue (`src/explainability/`) | 🔄 Next |
| **7–10. Product, MLOps & Automation** | FastAPI + Streamlit UI, Evidently drift reports, Docker, GitHub Actions CI, Airflow & Kafka | ⏳ Planned |

---

## Key Results (Chronological Holdout Test `2026-10..11`)

- **Mature Training Window:** `2025-01` to `2026-11` (`2026-12` excluded from training due to ~46% open orders / right-censoring bias; `1,231` open orders reserved in `data/processed/open_cohort.csv` for live scoring).
- **SLA Breach (`HistGradientBoostingClassifier`, calibrated):** `0.6552` ROC-AUC | `0.5153` PR-AUC | `61.88%` Precision@Top-10% | `0.2077` Brier (`14,989` test rows, `34.13%` breach rate).
- **RTO Risk (`LogisticRegression`, calibrated):** `0.6428` ROC-AUC | `0.0576` PR-AUC | `16.79%` Recall@Top-10% | `0.0343` Brier (`15,549` test rows, `3.60%` RTO rate).

---

## Repository Layout

```text
logistics-intelligence-system/
├── configs/config.yaml             # Paths, mature cutoff, leakage blocklist, INR cost matrix
├── docs/data_dictionary.md         # 7-table schema, grain, PK/FK, and T0 availability
├── notebooks/01_eda_foundation.ipynb
├── reports/eda_insights.md         # Integrity gates, signal hunt, cost matrix & ML benchmarks
├── src/
│   ├── data/                       # loader.py, validator.py, cohort.py
│   ├── features/                   # static_features.py, historical_features.py, pipeline.py
│   ├── models/                     # metrics.py, baseline.py, train.py, finalize.py
│   ├── utils/                      # logger.py
│   ├── explainability/             # Phase 6 (upcoming)
│   ├── api/                        # Phase 7 (upcoming)
│   └── ui/                         # Phase 7 (upcoming)
├── tests/                          # test_data_pipeline.py, test_features.py, test_models.py
└── requirements.txt
```

---

## Quickstart & Verification

```powershell
# 1. Run automated unit & leakage tests (12/12)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Validate raw data & build mature cohorts
.\.venv\Scripts\python.exe -c "from src.data.loader import load_config, load_raw_tables; from src.data.validator import validate_all; from src.data.cohort import build_base_table, build_model_cohorts, save_cohorts; cfg = load_config(); t = load_raw_tables(cfg); validate_all(t); save_cohorts(build_model_cohorts(build_base_table(t), cfg), cfg)"

# 3. Benchmark all models in MLflow
.\.venv\Scripts\python.exe -m src.models.train

# 4. Calibrate, evaluate Holdout Test once, and save .joblib artifacts
.\.venv\Scripts\python.exe -m src.models.finalize

# 5. View MLflow dashboard
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/mlflow.db
```
