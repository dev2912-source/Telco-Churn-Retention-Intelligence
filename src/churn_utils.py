"""Shared data loading and feature engineering utilities for Telco Churn."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "telco_churn.csv"

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "ChargesPerTenure",
    "IsEarlyLifecycle",
    "AboveAvgCharges",
    "ValueRatio",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def load_telco_data(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and clean the Telco Customer Churn CSV."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])
    return df


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom scikit-learn transformer that adds domain-driven churn features."""

    def fit(self, X: pd.DataFrame, y=None):
        self.avg_charge_ = float(X["MonthlyCharges"].mean())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(
            X["MonthlyCharges"]
        )
        X["ChargesPerTenure"] = X["MonthlyCharges"] / (X["tenure"] + 1)
        X["IsEarlyLifecycle"] = (X["tenure"] <= 12).astype(int)
        X["AboveAvgCharges"] = (X["MonthlyCharges"] > self.avg_charge_).astype(int)
        X["ValueRatio"] = X["TotalCharges"] / (
            X["MonthlyCharges"] * (X["tenure"] + 1) + 1
        )
        return X
