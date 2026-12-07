"""
ISM2411 Capstone - Small-Business Loan Portfolio
Author: Noah Burrill
Date: December 6, 2026

AI Disclosure: ChatGPT used as a Generator for Python
boilerplate, data-cleaning syntax, and code corrections.
"""

# Notes on the raw data:
# - column names are messy
# - some dates don't parse
# - money is stored as strings with $ and commas
# - a few industry typos
# - missing regions + credit scores
# - exact duplicates and a bunch of 9999 employee placeholders

# Business questions I'm answering:
# 1. Which industries have the highest observed default rates?
# 2. Which regions generate the most net profit?
# 3. How does default frequency vary by credit score group?

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "capstone_finance.csv"

CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

# ---------- 1. Load ----------
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print("Exact duplicates:", df.duplicated().sum())

# ---------- 2. Clean ----------
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# drop exact dups first
df = df.drop_duplicates().copy()

# mixed date formats – anything that doesn't parse gets dropped
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["application_date"]).copy()

# turn currency strings into numbers
for col in ["loan_amount", "profit"]:
    df[col] = pd.to_numeric(
        df[col]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce",
    )

# keep negative profits (real losses), but loan amount has to be positive
df = df[df["loan_amount"] > 0].copy()

# fix the obvious industry typos
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction",
})

# treat missing region as "Unknown" instead of dropping
df["region"] = df["region"].fillna("Unknown")

# 9999 looks like a placeholder, not real employee counts
df = df[df["employees"] != 9999].copy()

# flag missing credit scores so I can still use the rows for other analyses
df["credit_score_missing"] = df["credit_score"].isna()

print("\nClean shape:", df.shape)
print("Remaining missing values:\n", df.isnull().sum())
print("Remaining duplicates:", df.duplicated().sum())

# quick sanity check while I was working
print("Sample of cleaned industries:", df["industry"].unique()[:8])

# ---------- 3. Derived columns ----------
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["is_default"] = (df["loan_status"] == "Default").astype(int)

df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=[0, 619, 679, 739, 850],
    labels=["Below 620", "620-679", "680-739", "740+"],
)

# ---------- 4. Quick summary ----------
print(df.describe())
print("Total loan principal:", df["loan_amount"].sum())
print("Total net profit:", df["profit"].sum())
print("Overall default rate (%):", round(df["is_default"].mean() * 100, 2))
print(df["loan_status"].value_counts())

# ---------- 5. Q1 – Industry default rates ----------
industry_rates = (
    df.groupby("industry")["is_default"].mean() * 100
).sort_values(ascending=False)

print("\nIndustry default percentages:")
print(industry_rates.round(2))

plt.figure(figsize=(10, 5))
industry_rates.plot(kind="bar")
plt.title("Observed Default Rate by Industry")
plt.xlabel("Industry")
plt.ylabel("Loans in default (%)")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(CHARTS / "industry_default.png", dpi=150, bbox_inches="tight")
plt.close()

print(
    f"Highest default rate: {industry_rates.idxmax()} "
    f"({industry_rates.max():.2f}%)"
)

# ---------- 6. Q2 – Regional profit ----------
region_profit = (
    df.groupby("region")["profit"].sum().sort_values(ascending=False)
)

print("\nRegional net profit:")
print(region_profit.round(2))

plt.figure(figsize=(9, 5))
region_profit.plot(kind="bar")
plt.axhline(0, linewidth=0.8)
plt.title("Net Loan Profit by Region")
plt.xlabel("Region")
plt.ylabel("Net profit (USD)")
plt.ticklabel_format(style="plain", axis="y")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig(CHARTS / "regional_profit.png", dpi=150, bbox_inches="tight")
plt.close()

print(
    f"Highest net profit: {region_profit.idxmax()} "
    f"(${region_profit.max():,.2f})"
)

# ---------- 7. Q3 – Default rate by credit group ----------
score_rates = (
    df.groupby("credit_group", observed=True)["is_default"].mean() * 100
)

print("\nDefault % by credit score group:")
print(score_rates.round(2))

plt.figure(figsize=(8, 5))
score_rates.plot(kind="bar")
plt.title("Observed Default Rate by Credit Score Group")
plt.xlabel("Credit score group")
plt.ylabel("Loans in default (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHARTS / "credit_default.png", dpi=150, bbox_inches="tight")
plt.close()

print(
    f"Highest default rate in credit groups: {score_rates.idxmax()} "
    f"({score_rates.max():.2f}%)"
)