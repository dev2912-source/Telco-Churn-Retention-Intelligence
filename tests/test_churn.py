"""Unit and API tests for Telco Churn & Retention Intelligence."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from api.app import app  # noqa: E402
from src.churn_utils import ChurnFeatureEngineer, load_telco_data  # noqa: E402
from src.db_analytics import build_sqlite_warehouse, run_named_query  # noqa: E402


def test_load_telco_data():
    df = load_telco_data()
    assert len(df) == 7043
    assert df["TotalCharges"].isna().sum() == 0


def test_feature_engineer():
    df = load_telco_data().head(10).drop(columns=["customerID", "Churn"])
    eng = ChurnFeatureEngineer().fit(df)
    out = eng.transform(df)
    for col in ["ChargesPerTenure", "IsEarlyLifecycle", "AboveAvgCharges", "ValueRatio"]:
        assert col in out.columns
    assert out["IsEarlyLifecycle"].isin([0, 1]).all()


def test_sqlite_warehouse_queries(tmp_path):
    db_file = tmp_path / "test_warehouse.db"
    build_sqlite_warehouse(db_file)
    res = run_named_query("Cohort Churn & Revenue at Risk", db_path=db_file)
    assert not res.empty
    assert "churn_rate_pct" in res.columns


def test_api_health_and_predict():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True

        payload = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 70.70,
            "TotalCharges": 151.65,
        }
        pred = client.post("/predict", json=payload)
        assert pred.status_code == 200
        body = pred.json()["prediction"]
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert isinstance(body["top_shap_drivers"], list)

        batch = client.post("/predict/batch", json={"customers": [payload, payload]})
        assert batch.status_code == 200
        assert batch.json()["total_customers"] == 2
