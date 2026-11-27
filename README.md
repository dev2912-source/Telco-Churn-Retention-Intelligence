# Telco Customer Churn & Retention Intelligence Platform

An end-to-end **Data Science & Business Intelligence** platform that predicts customer churn, explains per-customer risk drivers with SHAP, optimizes retention targeting thresholds using LTV-vs-offer economics, and surfaces cohort analytics via SQLite Star Schema, FastAPI, and an interactive Plotly/Streamlit dashboard.

## Live Demo

- **Interactive Dashboard (Streamlit):** https://telco-churn-retention-analysis.streamlit.app/
- **REST API & Swagger Docs (FastAPI):** https://telco-churn-retention-intelligence.onrender.com/docs

---

## Architecture

```mermaid
flowchart LR
    A[telco_churn.csv] --> B[src/train.py<br/>SMOTE + CV + Profit Threshold]
    A --> C[src/db_analytics.py<br/>SQLite Star Schema]
    B --> D[models/churn_pipeline.pkl<br/>+ metrics.json]
    D --> E[api/app.py<br/>FastAPI + SHAP]
    D --> F[streamlit_app/app.py<br/>Plotly BI & Risk Dashboard]
    C --> F
```

---

## Key Features

- **Reproducible ML Pipeline (`src/train.py`):** Compares Logistic Regression, Random Forest, and XGBoost using 5-fold Stratified CV with `ChurnFeatureEngineer` + `ColumnTransformer` + `SMOTE` (zero data leakage).
- **Business-Cost Threshold Optimization:** Tunes the decision cutoff (`0.30` vs. default `0.50`) to maximize net retention profit (`saved_ltv * save_rate - offer_cost`), plus decile lift tables.
- **Per-Customer Explainability (`src/explain.py`):** Returns top churn-increasing and churn-reducing feature contributions in both the API and Streamlit UI.
- **SQL Star Schema Warehouse (`src/db_analytics.py`, `sql/queries.sql`):** Materializes `dim_customer`, `dim_plan`, and `fact_billing` in SQLite and runs cohort retention, window-function ranking, and revenue-at-risk queries.
- **Production FastAPI Service (`api/app.py`):** `/predict`, `/predict/batch`, `/model/info`, and `/` health endpoint with Pydantic v2 validation.
- **Interactive BI Dashboard (`streamlit_app/app.py`):** Multi-page Plotly dashboard with dynamic segment filters, single/batch scoring, ROI curves, and SQL explorer.
- **CI/CD & Containerization:** `pytest` suite (`tests/test_churn.py`), `Dockerfile`, `render.yaml`, and GitHub Actions workflow.

---

## Model Benchmark Results

Evaluated on the IBM Telco Customer Churn dataset (`7,043` customers, `26.5%` churn rate):

| Metric | Score (Best Model: Logistic Regression) |
| --- | --- |
| 5-Fold CV ROC-AUC | `0.8486 ± 0.0129` |
| Test ROC-AUC | `0.8462` |
| Test PR-AUC | `0.6607` |
| Test F1-Score | `0.6181` |
| Test Recall | `0.8048` |
| Profit-Optimal Threshold | `0.30` |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model & generate metrics.json
python -m src.train

# 3. Run automated tests
pytest -v

# 4. Launch FastAPI server
uvicorn api.app:app --reload --port 8000

# 5. Launch Streamlit dashboard
streamlit run streamlit_app/app.py
```

### Docker

```bash
docker build -t telco-churn-api .
docker run -p 8000:8000 telco-churn-api
```

---

## Project Structure

```text
telco-churn-retention-platform/
├── api/app.py                 # FastAPI REST service
├── data/telco_churn.csv       # IBM Telco dataset
├── models/                    # Trained pipeline & metrics.json
├── notebooks/                 # Exploratory & explainability notebooks
├── sql/queries.sql            # Analytical SQL queries & Star Schema DDL
├── src/
│   ├── churn_utils.py         # Data loader & ChurnFeatureEngineer
│   ├── db_analytics.py        # SQLite Star Schema builder & query runner
│   ├── explain.py             # Per-customer feature driver explainer
│   └── train.py               # CV training + profit threshold optimizer
├── streamlit_app/app.py       # Interactive Plotly BI & ML dashboard
├── tests/test_churn.py        # Unit & API tests
├── Dockerfile
├── render.yaml
└── requirements.txt
```
