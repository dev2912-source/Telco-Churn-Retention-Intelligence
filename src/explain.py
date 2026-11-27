"""SHAP explainability helper for single-customer churn predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def get_customer_shap_drivers(pipeline, customer_df: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Compute top-N SHAP feature contributions for a single customer row."""
    feat_eng = pipeline.named_steps["features"]
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    engineered = feat_eng.transform(customer_df)
    transformed = prep.transform(engineered)
    feature_names = list(prep.get_feature_names_out())

    if hasattr(model, "coef_"):
        # Linear model (e.g., LogisticRegression): exact local contribution = coef * x
        coefs = np.asarray(model.coef_).ravel()
        vals = coefs * np.asarray(transformed[0]).ravel()
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(transformed)

        # Handle binary classifiers that return [neg_vals, pos_vals] or 3D array
        if isinstance(shap_values, list):
            vals = np.asarray(shap_values[1])[0]
        elif np.asarray(shap_values).ndim == 3:
            vals = np.asarray(shap_values)[0, :, 1]
        else:
            vals = np.asarray(shap_values)[0]

    paired = []
    for raw_name, sv in zip(feature_names, vals):
        clean_name = raw_name.replace("num__", "").replace("cat__", "")
        paired.append(
            {
                "feature": clean_name,
                "shap_value": round(float(sv), 4),
                "direction": "increases_risk" if sv > 0 else "reduces_risk",
            }
        )

    paired.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return paired[:top_n]
