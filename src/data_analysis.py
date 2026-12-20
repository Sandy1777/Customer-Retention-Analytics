
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# CUSTOMER RETENTION ANALYTICS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "European_Bank.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nCUSTOMER RETENTION ANALYTICS")
print("=" * 55)

# 1. Load dataset
print("\n[1/7] Loading dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

required_columns = [
    "CustomerId", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "Exited"
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

print(f"Dataset loaded successfully: {len(df):,} customers")

# 2. Data quality
print("\n[2/7] Checking data quality...")

quality = pd.DataFrame({
    "Metric": [
        "Total customers",
        "Total columns",
        "Missing values",
        "Duplicate rows",
        "Duplicate customer IDs"
    ],
    "Value": [
        len(df),
        len(df.columns),
        int(df.isnull().sum().sum()),
        int(df.duplicated().sum()),
        int(df["CustomerId"].duplicated().sum())
    ]
})

quality.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)

# 3. Main business KPIs
print("\n[3/7] Calculating retention KPIs...")

total = len(df)
exited = int(df["Exited"].sum())
retained = total - exited

churn_rate = (exited / total * 100) if total else 0
retention_rate = (retained / total * 100) if total else 0

active_customers = df[df["IsActiveMember"] == 1]
inactive_customers = df[df["IsActiveMember"] == 0]

active_churn = (
    active_customers["Exited"].mean() * 100
    if len(active_customers) else 0
)

inactive_churn = (
    inactive_customers["Exited"].mean() * 100
    if len(inactive_customers) else 0
)

positive_balance = df[df["Balance"] > 0]
inactive_positive_balance = positive_balance[
    positive_balance["IsActiveMember"] == 0
]

high_balance_disengagement = (
    len(inactive_positive_balance) / len(positive_balance) * 100
    if len(positive_balance) else 0
)

kpis = pd.DataFrame({
    "KPI": [
        "Total Customers",
        "Retained Customers",
        "Exited Customers",
        "Retention Rate (%)",
        "Churn Rate (%)",
        "Active Customer Churn Rate (%)",
        "Inactive Customer Churn Rate (%)",
        "Positive Balance Customers",
        "Inactive Positive Balance Customers",
        "High-Balance Disengagement Rate (%)"
    ],
    "Value": [
        total,
        retained,
        exited,
        round(retention_rate, 2),
        round(churn_rate, 2),
        round(active_churn, 2),
        round(inactive_churn, 2),
        len(positive_balance),
        len(inactive_positive_balance),
        round(high_balance_disengagement, 2)
    ]
})

kpis.to_csv(OUTPUT_DIR / "kpi_summary.csv", index=False)

# 4. Group analysis helper
print("\n[4/7] Analysing customer groups...")

def churn_analysis(column, filename, label=None):
    result = (
        df.groupby(column, dropna=False)
        .agg(
            Customers=("Exited", "size"),
            Exited_Customers=("Exited", "sum"),
            Churn_Rate=("Exited", "mean")
        )
        .reset_index()
    )

    result["Retained_Customers"] = (
        result["Customers"] - result["Exited_Customers"]
    )

    result["Churn_Rate_Percent"] = (
        result["Churn_Rate"] * 100
    ).round(2)

    result = result.drop(columns=["Churn_Rate"])

    if label:
        result = result.rename(columns={column: label})

    result.to_csv(OUTPUT_DIR / filename, index=False)
    print(f"Saved: {filename}")

churn_analysis(
    "IsActiveMember",
    "churn_by_engagement.csv",
    "Engagement_Status"
)

churn_analysis(
    "NumOfProducts",
    "churn_by_products.csv",
    "Product_Count"
)

churn_analysis(
    "Geography",
    "churn_by_geography.csv",
    "Geography"
)

churn_analysis(
    "Gender",
    "churn_by_gender.csv",
    "Gender"
)

churn_analysis(
    "Tenure",
    "churn_by_tenure.csv",
    "Tenure_Years"
)

churn_analysis(
    "HasCrCard",
    "churn_by_credit_card.csv",
    "Credit_Card_Status"
)

# 5. Age group analysis
print("\n[5/7] Analysing age groups...")

age_bins = [0, 30, 40, 50, 60, float("inf")]
age_labels = ["Under 30", "30-40", "40-50", "50-60", "Above 60"]

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=age_bins,
    labels=age_labels,
    include_lowest=True
)

churn_analysis(
    "Age_Group",
    "churn_by_age_group.csv",
    "Age_Group"
)

# 6. Financial analysis
print("\n[6/7] Analysing customer balances...")

balance_analysis = (
    df.groupby("Exited")
    .agg(
        Customers=("CustomerId", "size"),
        Average_Balance=("Balance", "mean"),
        Median_Balance=("Balance", "median"),
        Average_Salary=("EstimatedSalary", "mean")
    )
    .reset_index()
)

balance_analysis["Customer_Status"] = balance_analysis["Exited"].map({
    0: "Retained",
    1: "Exited"
})

balance_analysis = balance_analysis.drop(columns=["Exited"])

balance_analysis.to_csv(
    OUTPUT_DIR / "balance_by_exit.csv",
    index=False
)

# Positive-balance inactive customer list
high_value_inactive = df[
    (df["Balance"] > 0) &
    (df["IsActiveMember"] == 0)
].copy()

high_value_inactive = high_value_inactive.sort_values(
    "Balance",
    ascending=False
)

high_value_inactive.to_csv(
    OUTPUT_DIR / "high_balance_inactive_customers.csv",
    index=False
)

# 7. Summary report
print("\n[7/7] Creating executive summary...")

summary = f"""
CUSTOMER RETENTION ANALYTICS - EXECUTIVE SUMMARY
================================================

DATASET
Total customers: {total:,}
Total columns: {len(df.columns)}
Missing values: {int(df.isnull().sum().sum())}
Duplicate rows: {int(df.duplicated().sum())}

RETENTION PERFORMANCE
Retained customers: {retained:,}
Exited customers: {exited:,}
Retention rate: {retention_rate:.2f}%
Churn rate: {churn_rate:.2f}%

CUSTOMER ENGAGEMENT
Active customer churn rate: {active_churn:.2f}%
Inactive customer churn rate: {inactive_churn:.2f}%

BALANCE AND ENGAGEMENT
Positive-balance customers: {len(positive_balance):,}
Inactive positive-balance customers: {len(inactive_positive_balance):,}
High-balance disengagement rate: {high_balance_disengagement:.2f}%

IMPORTANT NOTES
- These findings describe associations, not proven causes.
- Customer segments should be evaluated using their sample sizes.
- The Year column should not be used as a predictive feature
  because the dataset contains only one year.
- Predictive modelling will be performed separately.
"""

(OUTPUT_DIR / "executive_summary.txt").write_text(
    summary,
    encoding="utf-8"
)

print("\n" + "=" * 55)
print("ANALYSIS COMPLETED SUCCESSFULLY!")
print(f"Total customers: {total:,}")
print(f"Retention rate: {retention_rate:.2f}%")
print(f"Churn rate: {churn_rate:.2f}%")
print(f"\nAll reports saved in:\n{OUTPUT_DIR}")
print("=" * 55)
