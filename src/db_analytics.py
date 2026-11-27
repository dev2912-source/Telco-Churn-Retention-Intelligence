"""SQLite Star Schema warehouse and analytical SQL query runner."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd
from src.churn_utils import load_telco_data

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "telco_warehouse.db"


def build_sqlite_warehouse(db_path: Path | str = DB_PATH) -> Path:
    """Materialize the Telco dataset into a SQLite Star Schema warehouse."""
    db_file = Path(db_path)
    df = load_telco_data()

    with sqlite3.connect(db_file) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)

        dim_customer = df[["customerID", "gender", "SeniorCitizen", "Partner", "Dependents"]].copy()
        dim_customer.to_sql("dim_customer", conn, if_exists="replace", index=False)

        dim_plan = (
            df[
                [
                    "Contract",
                    "InternetService",
                    "PhoneService",
                    "OnlineSecurity",
                    "TechSupport",
                    "PaperlessBilling",
                    "PaymentMethod",
                ]
            ]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        dim_plan["plan_id"] = dim_plan.index + 1
        dim_plan.to_sql("dim_plan", conn, if_exists="replace", index=False)

        merged = df.merge(
            dim_plan,
            on=[
                "Contract",
                "InternetService",
                "PhoneService",
                "OnlineSecurity",
                "TechSupport",
                "PaperlessBilling",
                "PaymentMethod",
            ],
            how="left",
        )
        fact_billing = merged[
            ["customerID", "plan_id", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
        ].copy()
        fact_billing["is_churned"] = (fact_billing["Churn"] == "Yes").astype(int)
        fact_billing.to_sql("fact_billing", conn, if_exists="replace", index=False)

    return db_file


ANALYTICAL_QUERIES = {
    "Cohort Churn & Revenue at Risk": """
        SELECT
            CASE
                WHEN tenure BETWEEN 0 AND 6 THEN '01. 0-6 months'
                WHEN tenure BETWEEN 7 AND 12 THEN '02. 7-12 months'
                WHEN tenure BETWEEN 13 AND 24 THEN '03. 13-24 months'
                WHEN tenure BETWEEN 25 AND 48 THEN '04. 25-48 months'
                ELSE '05. 49+ months'
            END AS tenure_cohort,
            COUNT(*) AS customers,
            SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
            ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct,
            ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_at_risk
        FROM customers
        GROUP BY tenure_cohort
        ORDER BY tenure_cohort;
    """,
    "Contract x Internet Service Matrix": """
        SELECT
            Contract,
            InternetService,
            COUNT(*) AS customers,
            ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct,
            ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge,
            ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2) AS monthly_rev_at_risk
        FROM customers
        GROUP BY Contract, InternetService
        ORDER BY churn_rate_pct DESC;
    """,
    "Payment Method Churn Breakdown": """
        SELECT
            PaymentMethod,
            COUNT(*) AS customers,
            ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 2) AS churn_rate_pct,
            ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
        FROM customers
        GROUP BY PaymentMethod
        ORDER BY churn_rate_pct DESC;
    """,
    "Top High-Value At-Risk Customers": """
        SELECT
            f.customerID,
            p.Contract,
            p.InternetService,
            f.tenure,
            ROUND(f.MonthlyCharges, 2) AS MonthlyCharges,
            ROUND(f.TotalCharges, 2) AS TotalCharges,
            RANK() OVER (ORDER BY f.MonthlyCharges DESC) AS charge_rank
        FROM fact_billing f
        JOIN dim_plan p ON f.plan_id = p.plan_id
        WHERE p.Contract = 'Month-to-month'
          AND f.MonthlyCharges > 75
          AND f.tenure <= 12
        ORDER BY f.MonthlyCharges DESC
        LIMIT 15;
    """,
}


def run_named_query(query_name: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Execute one of the predefined analytical SQL queries."""
    db_file = Path(db_path)
    if not db_file.exists():
        build_sqlite_warehouse(db_file)
    sql = ANALYTICAL_QUERIES[query_name]
    with sqlite3.connect(db_file) as conn:
        return pd.read_sql_query(sql, conn)
