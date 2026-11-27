"""Telco Customer Churn & Retention Intelligence — Interactive BI & ML Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.churn_utils import ChurnFeatureEngineer, load_telco_data  # noqa: F401, E402
from src.db_analytics import ANALYTICAL_QUERIES, run_named_query  # noqa: E402
from src.explain import get_customer_shap_drivers  # noqa: E402

MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.pkl"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

st.set_page_config(
    page_title="Telco Churn & Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def get_data():
    return load_telco_data()


model = load_model()
metrics = load_metrics()
df = get_data()

# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Churn Intelligence")
    st.caption("ML Pipeline · SHAP · SQL Star Schema")
    page = st.radio(
        "Workspace",
        [
            "Executive BI Dashboard",
            "Customer Risk Predictor (SHAP)",
            "Batch Scoring",
            "Model & ROI Optimization",
            "SQL Warehouse Explorer",
        ],
    )
    st.divider()
    if metrics:
        bm = metrics["best_metrics"]
        st.markdown(f"**Active Model:** `{metrics['best_model']}`")
        st.markdown(
            f"**ROC-AUC:** `{bm['test_roc_auc']:.3f}` | **PR-AUC:** `{bm['test_pr_auc']:.3f}`"
        )
        st.markdown(
            f"**Optimal Threshold:** `{metrics['optimal_threshold']['threshold']:.2f}`"
        )

# ── Page 1: Executive BI Dashboard ────────────────────────────────────────────
if page == "Executive BI Dashboard":
    st.title("Executive Customer Churn & Revenue Dashboard")
    st.markdown("Interactive segmentation across **7,043** telecom accounts.")

    f1, f2, f3 = st.columns(3)
    contracts = f1.multiselect(
        "Contract Type",
        sorted(df["Contract"].unique()),
        default=sorted(df["Contract"].unique()),
    )
    internet = f2.multiselect(
        "Internet Service",
        sorted(df["InternetService"].unique()),
        default=sorted(df["InternetService"].unique()),
    )
    payments = f3.multiselect(
        "Payment Method",
        sorted(df["PaymentMethod"].unique()),
        default=sorted(df["PaymentMethod"].unique()),
    )

    filtered = df[
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet)
        & df["PaymentMethod"].isin(payments)
    ]

    if filtered.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    total = len(filtered)
    churned = int((filtered["Churn"] == "Yes").sum())
    churn_rate = churned / total * 100
    rev_at_risk = float(filtered.loc[filtered["Churn"] == "Yes", "MonthlyCharges"].sum())
    avg_ltv = float(filtered["TotalCharges"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers in Segment", f"{total:,}")
    c2.metric("Churn Rate", f"{churn_rate:.1f}%", f"{churned:,} churned")
    c3.metric("Monthly Revenue at Risk", f"${rev_at_risk:,.0f}")
    c4.metric("Avg Total Charges", f"${avg_ltv:,.0f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        ct = (
            filtered.groupby("Contract", as_index=False)["Churn"]
            .apply(lambda s: round((s == "Yes").mean() * 100, 2))
            .rename(columns={"Churn": "Churn Rate (%)"})
        )
        fig = px.bar(
            ct,
            x="Contract",
            y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale="RdYlGn_r",
            title="Churn Rate by Contract Type",
            text="Churn Rate (%)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            barmode="overlay",
            nbins=24,
            title="Tenure Distribution by Churn Status",
            color_discrete_map={"No": "#2e7d32", "Yes": "#d32f2f"},
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.box(
            filtered,
            x="InternetService",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges by Internet Service & Churn",
            color_discrete_map={"No": "#2e7d32", "Yes": "#d32f2f"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        pm = (
            filtered.groupby("PaymentMethod", as_index=False)["Churn"]
            .apply(lambda s: round((s == "Yes").mean() * 100, 2))
            .rename(columns={"Churn": "Churn Rate (%)"})
            .sort_values("Churn Rate (%)", ascending=True)
        )
        fig = px.bar(
            pm,
            y="PaymentMethod",
            x="Churn Rate (%)",
            orientation="h",
            title="Churn Rate by Payment Method",
            color="Churn Rate (%)",
            color_continuous_scale="Reds",
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Page 2: Customer Risk Predictor (SHAP) ────────────────────────────────────
elif page == "Customer Risk Predictor (SHAP)":
    st.title("Customer Risk Predictor & Live SHAP Explainability")
    if model is None:
        st.error("Model not found. Run `python -m src.train` first.")
        st.stop()

    threshold = metrics["optimal_threshold"]["threshold"] if metrics else 0.5

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", ["Female", "Male"])
        senior = c2.selectbox("Senior Citizen", [0, 1])
        partner = c3.selectbox("Partner", ["Yes", "No"])
        c4, c5, c6 = st.columns(3)
        dependents = c4.selectbox("Dependents", ["No", "Yes"])
        tenure = c5.slider("Tenure (months)", 0, 72, 3)
        contract = c6.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

        s1, s2, s3 = st.columns(3)
        phone = s1.selectbox("Phone Service", ["Yes", "No"])
        multi = s2.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = s3.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        s4, s5, s6 = st.columns(3)
        security = s4.selectbox("Online Security", ["No", "Yes", "No internet service"])
        backup = s5.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device = s6.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        s7, s8, s9 = st.columns(3)
        tech = s7.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        tv = s8.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies_s = s9.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        b1, b2, b3, b4 = st.columns(4)
        billing = b1.selectbox("Paperless Billing", ["Yes", "No"])
        payment = b2.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = b3.number_input("Monthly Charges ($)", 0.0, 200.0, 75.0, 0.5)
        total_c = b4.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly * max(tenure, 1)), 10.0)

        submitted = st.form_submit_button("Predict Churn & Explain", use_container_width=True)

    if submitted:
        inp_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone,
                    "MultipleLines": multi,
                    "InternetService": internet,
                    "OnlineSecurity": security,
                    "OnlineBackup": backup,
                    "DeviceProtection": device,
                    "TechSupport": tech,
                    "StreamingTV": tv,
                    "StreamingMovies": movies_s,
                    "Contract": contract,
                    "PaperlessBilling": billing,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total_c,
                }
            ]
        )
        prob = float(model.predict_proba(inp_df)[0][1])
        pred = prob >= threshold
        risk = "HIGH" if prob >= 0.7 else ("MEDIUM" if prob >= threshold else "LOW")

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction (Profit-Optimized)", "WILL CHURN" if pred else "WILL STAY")
        m2.metric("Churn Probability", f"{prob * 100:.1f}%", f"Threshold: {threshold:.2f}")
        m3.metric("Risk Tier", risk)

        drivers = get_customer_shap_drivers(model, inp_df, top_n=7)
        if drivers:
            drv_df = pd.DataFrame(drivers).sort_values("shap_value")
            fig = px.bar(
                drv_df,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "increases_risk": "#d32f2f",
                    "reduces_risk": "#2e7d32",
                },
                title="Top Per-Customer SHAP Churn Drivers",
            )
            st.plotly_chart(fig, use_container_width=True)

# ── Page 3: Batch Scoring ─────────────────────────────────────────────────────
elif page == "Batch Scoring":
    st.title("Batch Customer Churn Scoring")
    if model is None:
        st.error("Model not found. Run `python -m src.train` first.")
        st.stop()

    uploaded = st.file_uploader("Upload CSV or Excel customer file", type=["csv", "xlsx"])
    use_sample = st.checkbox("Use 200-row sample from Telco dataset", value=True)

    batch_df = None
    if uploaded:
        batch_df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    elif use_sample:
        batch_df = df.drop(columns=["Churn"], errors="ignore").head(200).copy()

    if batch_df is not None and st.button("Run Batch Predictions"):
        clean_df = batch_df.drop(columns=["customerID", "Churn"], errors="ignore")
        probs = model.predict_proba(clean_df)[:, 1]
        threshold = metrics["optimal_threshold"]["threshold"] if metrics else 0.5
        preds = probs >= threshold

        out = batch_df.copy()
        out["Churn_Probability_Pct"] = (probs * 100).round(1)
        out["Action_Flag"] = ["TARGET_RETENTION" if p else "NO_ACTION" for p in preds]

        c1, c2, c3 = st.columns(3)
        c1.metric("Scored Customers", len(out))
        c2.metric("Flagged for Retention", int(preds.sum()), f"{preds.mean() * 100:.1f}%")
        c3.metric(
            "Monthly Revenue Flagged",
            f"${out.loc[preds, 'MonthlyCharges'].sum():,.0f}" if "MonthlyCharges" in out.columns else "N/A",
        )

        st.dataframe(out.sort_values("Churn_Probability_Pct", ascending=False), use_container_width=True)
        st.download_button(
            "Download Scored CSV",
            out.to_csv(index=False),
            "churn_batch_predictions.csv",
            "text/csv",
        )

# ── Page 4: Model & ROI Optimization ──────────────────────────────────────────
elif page == "Model & ROI Optimization":
    st.title("Model Benchmarking & Business ROI Optimization")
    if not metrics:
        st.warning("Run `python -m src.train` to generate model benchmarks.")
        st.stop()

    comp_df = pd.DataFrame(metrics["model_comparison"]).T.reset_index().rename(columns={"index": "Model"})
    st.subheader("Cross-Validation & Test Set Comparison")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        curve_df = pd.DataFrame(metrics["profit_curve"])
        opt = metrics["optimal_threshold"]
        fig = px.line(
            curve_df,
            x="threshold",
            y="net_profit",
            title=f"Net Retention Profit vs. Decision Threshold (Best = {opt['threshold']:.2f})",
        )
        fig.add_vline(x=opt["threshold"], line_dash="dash", line_color="green")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        lift_df = pd.DataFrame(metrics["decile_lift"])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=lift_df["decile"], y=lift_df["churn_rate"] * 100, name="Decile Churn Rate (%)"))
        fig.add_trace(
            go.Scatter(
                x=lift_df["decile"],
                y=lift_df["cumulative_capture_pct"],
                name="Cumulative Churn Capture (%)",
                yaxis="y2",
                mode="lines+markers",
            )
        )
        fig.update_layout(
            title="Decile Lift & Cumulative Churn Capture",
            yaxis=dict(title="Decile Churn Rate (%)"),
            yaxis2=dict(title="Cumulative Capture (%)", overlaying="y", side="right"),
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Page 5: SQL Warehouse Explorer ────────────────────────────────────────────
elif page == "SQL Warehouse Explorer":
    st.title("SQLite Star Schema & Analytical Queries")
    st.markdown("Backed by `dim_customer`, `dim_plan`, and `fact_billing` tables.")
    q_name = st.selectbox("Select Analytical Query", list(ANALYTICAL_QUERIES.keys()))
    st.code(ANALYTICAL_QUERIES[q_name].strip(), language="sql")
    res_df = run_named_query(q_name)
    st.dataframe(res_df, use_container_width=True, hide_index=True)
