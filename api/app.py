"""Customer Churn & Retention Intelligence API (FastAPI + Pydantic v2 + SHAP)."""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.churn_utils import ChurnFeatureEngineer  # noqa: F401, E402
from src.explain import get_customer_shap_drivers  # noqa: E402

MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.pkl"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

state = {"model": None, "metrics": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load trained pipeline and evaluation metadata on startup."""
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            state["metrics"] = json.load(f)
    yield
    state["model"] = None
    state["metrics"] = None


app = FastAPI(
    title="Telco Churn & Retention Intelligence API",
    description="Real-time & batch customer churn scoring with SHAP explainability and business-optimized thresholds.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    gender: str = Field("Male", description="Male or Female")
    SeniorCitizen: int = Field(0, ge=0, le=1, description="0 = No, 1 = Yes")
    Partner: str = Field("Yes", description="Yes or No")
    Dependents: str = Field("No", description="Yes or No")
    tenure: int = Field(12, ge=0, le=72, description="Months with company (0-72)")
    PhoneService: str = Field("Yes", description="Yes or No")
    MultipleLines: str = Field("No", description="Yes, No, or No phone service")
    InternetService: str = Field("Fiber optic", description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field("No", description="Yes, No, or No internet service")
    OnlineBackup: str = Field("No", description="Yes, No, or No internet service")
    DeviceProtection: str = Field("No", description="Yes, No, or No internet service")
    TechSupport: str = Field("No", description="Yes, No, or No internet service")
    StreamingTV: str = Field("No", description="Yes, No, or No internet service")
    StreamingMovies: str = Field("No", description="Yes, No, or No internet service")
    Contract: str = Field("Month-to-month", description="Month-to-month, One year, Two year")
    PaperlessBilling: str = Field("Yes", description="Yes or No")
    PaymentMethod: str = Field(
        "Electronic check",
        description="Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)",
    )
    MonthlyCharges: float = Field(70.0, ge=0)
    TotalCharges: float = Field(840.0, ge=0)


class BatchInput(BaseModel):
    customers: list[CustomerInput]


def _get_threshold() -> float:
    metrics = state.get("metrics") or {}
    return float(metrics.get("optimal_threshold", {}).get("threshold", 0.5))


def _score_customer(customer: CustomerInput, include_shap: bool = True) -> dict:
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.train` first.")

    df = pd.DataFrame([customer.model_dump()])
    prob = float(model.predict_proba(df)[0][1])
    threshold = _get_threshold()
    pred = bool(prob >= threshold)
    risk_level = "HIGH" if prob >= 0.7 else ("MEDIUM" if prob >= threshold else "LOW")

    recommendations = []
    if customer.Contract == "Month-to-month":
        recommendations.append("Offer discounted annual contract upgrade to lock in tenure.")
    if customer.tenure <= 12:
        recommendations.append("Enroll in early-lifecycle onboarding & check-in campaign.")
    if customer.MonthlyCharges > 70:
        recommendations.append("Offer targeted loyalty bundle or bill credit.")
    if customer.InternetService == "Fiber optic" and customer.OnlineSecurity == "No":
        recommendations.append("Bundle Online Security / Tech Support to increase stickiness.")
    if not recommendations:
        recommendations.append("Low risk — maintain standard engagement.")

    response = {
        "churn_prediction": pred,
        "decision_threshold": threshold,
        "churn_probability": round(prob, 4),
        "churn_probability_pct": f"{prob * 100:.1f}%",
        "risk_level": risk_level,
        "recommendations": recommendations,
    }

    if include_shap:
        try:
            response["top_shap_drivers"] = get_customer_shap_drivers(model, df, top_n=5)
        except Exception:
            response["top_shap_drivers"] = []

    return response


@app.get("/", tags=["Health"])
def health():
    return {
        "status": "ok",
        "service": "Telco Churn & Retention Intelligence API",
        "version": "2.0.0",
        "model_loaded": state["model"] is not None,
    }


@app.post("/predict", tags=["Prediction"])
def predict_single(customer: CustomerInput):
    """Predict churn probability, optimal-threshold decision, and top SHAP drivers."""
    return {"customer": customer.model_dump(), "prediction": _score_customer(customer, include_shap=True)}


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(batch: BatchInput):
    """Score multiple customers in a single request."""
    if not batch.customers:
        raise HTTPException(status_code=400, detail="customers list cannot be empty")
    results = []
    for i, customer in enumerate(batch.customers):
        res = _score_customer(customer, include_shap=False)
        res["customer_index"] = i
        results.append(res)

    churn_count = sum(1 for r in results if r["churn_prediction"])
    return {
        "total_customers": len(results),
        "predicted_churners": churn_count,
        "churn_rate_pct": f"{churn_count / len(results) * 100:.1f}%",
        "predictions": results,
    }


@app.get("/model/info", tags=["Model"])
def model_info():
    """Return dynamic model metadata and evaluation metrics from metrics.json."""
    if state["metrics"] is None:
        return {"status": "metrics.json not found — run `python -m src.train`"}
    m = state["metrics"]
    return {
        "best_model": m.get("best_model"),
        "trained_at_utc": m.get("trained_at_utc"),
        "dataset_rows": m.get("dataset_rows"),
        "churn_rate": m.get("churn_rate"),
        "best_metrics": m.get("best_metrics"),
        "optimal_threshold": m.get("optimal_threshold"),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api.app:app", host="0.0.0.0", port=port, reload=True)
