"""Reproducible training, model comparison, and business-threshold optimization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.churn_utils import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ChurnFeatureEngineer,
    load_telco_data,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def build_preprocessor() -> ColumnTransformer:
    """Build numeric and categorical preprocessing ColumnTransformer."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def optimize_profit_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    offer_cost: float = 25.0,
    saved_ltv: float = 400.0,
    save_rate: float = 0.35,
) -> dict:
    """Find the probability threshold that maximizes net retention profit."""
    thresholds = np.round(np.linspace(0.15, 0.85, 71), 2)
    best = {"threshold": 0.50, "net_profit": float("-inf")}
    curve = []

    for thr in thresholds:
        pred = (y_prob >= thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        targeted = tp + fp
        net_profit = (tp * save_rate * saved_ltv) - (targeted * offer_cost)
        curve.append(
            {
                "threshold": float(thr),
                "net_profit": round(float(net_profit), 2),
                "targeted_customers": targeted,
            }
        )
        if net_profit > best["net_profit"]:
            best = {
                "threshold": float(thr),
                "net_profit": round(float(net_profit), 2),
                "targeted_customers": targeted,
                "true_positives": tp,
                "false_positives": fp,
            }

    return {"optimal": best, "curve": curve}


def compute_decile_lift(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict]:
    """Compute top-decile capture rates for retention targeting."""
    df_eval = pd.DataFrame({"y_true": y_true, "y_prob": y_prob}).sort_values(
        "y_prob", ascending=False
    )
    total_churners = max(int(df_eval["y_true"].sum()), 1)
    df_eval["decile"] = pd.qcut(
        np.arange(len(df_eval)), q=10, labels=[f"D{i}" for i in range(1, 11)]
    )
    rows = []
    cum_churners = 0
    for decile, grp in df_eval.groupby("decile", observed=False):
        churners = int(grp["y_true"].sum())
        cum_churners += churners
        rows.append(
            {
                "decile": str(decile),
                "customers": int(len(grp)),
                "churners": churners,
                "churn_rate": round(float(grp["y_true"].mean()), 4),
                "cumulative_capture_pct": round(cum_churners / total_churners * 100, 1),
            }
        )
    return rows


def train_and_evaluate(
    data_path: Path | str | None = None,
    models_dir: Path | str = MODELS_DIR,
) -> dict:
    """Train candidate pipelines, benchmark with CV, and persist the best model."""
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    df = load_telco_data(data_path) if data_path else load_telco_data()
    X = df.drop(columns=["customerID", "Churn"], errors="ignore")
    y = (df["Churn"] == "Yes").astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison = {}
    best_name = None
    best_auc = -1.0
    best_pipe = None
    best_probs = None

    for name, clf in candidates.items():
        pipe = ImbPipeline(
            [
                ("features", ChurnFeatureEngineer()),
                ("prep", build_preprocessor()),
                ("smote", SMOTE(random_state=42)),
                ("model", clf),
            ]
        )
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_test, probs))
        pr_auc = float(average_precision_score(y_test, probs))
        f1 = float(f1_score(y_test, preds))
        prec = float(precision_score(y_test, preds))
        rec = float(recall_score(y_test, preds))
        brier = float(brier_score_loss(y_test, probs))

        comparison[name] = {
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "test_roc_auc": round(roc_auc, 4),
            "test_pr_auc": round(pr_auc, 4),
            "test_f1": round(f1, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            "test_brier": round(brier, 4),
        }

        if roc_auc > best_auc:
            best_auc = roc_auc
            best_name = name
            best_pipe = pipe
            best_probs = probs

    profit_analysis = optimize_profit_threshold(y_test, best_probs)
    decile_lift = compute_decile_lift(y_test, best_probs)

    joblib.dump(best_pipe, models_path / "churn_pipeline.pkl")

    metrics_payload = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "best_metrics": comparison[best_name],
        "model_comparison": comparison,
        "optimal_threshold": profit_analysis["optimal"],
        "profit_curve": profit_analysis["curve"],
        "decile_lift": decile_lift,
    }

    with open(models_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Best model: {results['best_model']}")
    print("Metrics:", json.dumps(results["best_metrics"], indent=2))
    print("Optimal business threshold:", results["optimal_threshold"])
