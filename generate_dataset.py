"""
============================================================
  Marketing Funnel Dataset Generator — Canada (Realistic)
  Author  : Senior Data Analyst
  Purpose : Generate a clean, structured CSV dataset for
            Marketing Funnel & Conversion Performance Analysis
============================================================
"""

import pandas as pd
import numpy as np
import random
from datetime import date, timedelta

# ─── Reproducibility ────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ─── Configuration ──────────────────────────────────────────
START_DATE  = date(2024, 1, 1)
END_DATE    = date(2024, 12, 31)
NUM_RECORDS = 500          # one row = one campaign-day combination

# ─── Lookup Tables ──────────────────────────────────────────
TRAFFIC_SOURCES = {
    "Google Ads"  : {"weight": 0.30, "base_visitors": 800, "lead_rate": (0.08, 0.18), "cust_rate": (0.15, 0.30)},
    "Facebook Ads": {"weight": 0.25, "base_visitors": 650, "lead_rate": (0.06, 0.14), "cust_rate": (0.12, 0.25)},
    "Organic SEO" : {"weight": 0.20, "base_visitors": 500, "lead_rate": (0.10, 0.20), "cust_rate": (0.20, 0.35)},
    "Email"       : {"weight": 0.15, "base_visitors": 300, "lead_rate": (0.14, 0.28), "cust_rate": (0.25, 0.45)},
    "LinkedIn Ads": {"weight": 0.07, "base_visitors": 200, "lead_rate": (0.09, 0.18), "cust_rate": (0.18, 0.32)},
    "Referral"    : {"weight": 0.03, "base_visitors": 120, "lead_rate": (0.12, 0.22), "cust_rate": (0.22, 0.40)},
}

CAMPAIGNS = [
    "Summer Sale 2024",
    "Back to School",
    "Black Friday",
    "New Year Promo",
    "Spring Launch",
    "Loyalty Rewards",
    "Brand Awareness",
    "Product Launch Q2",
    "Holiday Season",
    "Retargeting Q3",
]

DEVICE_TYPES = ["Desktop", "Mobile", "Tablet"]
DEVICE_WEIGHTS = [0.45, 0.45, 0.10]

CANADIAN_PROVINCES = [
    "Ontario", "Quebec", "British Columbia",
    "Alberta", "Manitoba", "Nova Scotia",
]
PROVINCE_WEIGHTS = [0.38, 0.23, 0.15, 0.12, 0.07, 0.05]

# Revenue per customer varies by source (in CAD)
REVENUE_PER_CUSTOMER = {
    "Google Ads"  : (120, 350),
    "Facebook Ads": (90,  280),
    "Organic SEO" : (150, 420),
    "Email"       : (180, 500),
    "LinkedIn Ads": (200, 600),
    "Referral"    : (160, 450),
}

# ─── Date Range ─────────────────────────────────────────────
all_dates = [START_DATE + timedelta(days=i)
             for i in range((END_DATE - START_DATE).days + 1)]

# ─── Row Generator ──────────────────────────────────────────
rows = []
sources = list(TRAFFIC_SOURCES.keys())
source_weights = [TRAFFIC_SOURCES[s]["weight"] for s in sources]

for _ in range(NUM_RECORDS):
    record_date = random.choice(all_dates)

    # Seasonality multiplier (higher in Q4)
    month = record_date.month
    if month in [11, 12]:
        season_mult = 1.40
    elif month in [6, 7, 8]:
        season_mult = 1.15
    elif month in [1, 2]:
        season_mult = 0.80
    else:
        season_mult = 1.00

    # Pick source
    source = random.choices(sources, weights=source_weights, k=1)[0]
    cfg    = TRAFFIC_SOURCES[source]

    # Visitors with noise
    visitors = max(
        10,
        int(np.random.normal(cfg["base_visitors"] * season_mult,
                             cfg["base_visitors"] * 0.25))
    )

    # Lead rate — random within source range
    lead_rate = random.uniform(*cfg["lead_rate"])
    leads     = max(0, int(visitors * lead_rate * np.random.normal(1, 0.10)))
    leads     = min(leads, visitors)   # leads ≤ visitors

    # Customer rate applied on leads
    cust_rate  = random.uniform(*cfg["cust_rate"])
    customers  = max(0, int(leads * cust_rate * np.random.normal(1, 0.12)))
    customers  = min(customers, leads)  # customers ≤ leads

    # Revenue
    rev_low, rev_high = REVENUE_PER_CUSTOMER[source]
    avg_revenue       = random.uniform(rev_low, rev_high)
    revenue           = round(customers * avg_revenue * np.random.normal(1, 0.08), 2)
    revenue           = max(0, revenue)

    # Cost per click / ad spend (CAD)
    if "Ads" in source:
        ad_spend = round(visitors * random.uniform(0.50, 2.50), 2)
    elif source == "Email":
        ad_spend = round(visitors * random.uniform(0.05, 0.20), 2)
    else:
        ad_spend = round(visitors * random.uniform(0.10, 0.60), 2)

    rows.append({
        "Date"           : record_date.strftime("%Y-%m-%d"),
        "Traffic_Source" : source,
        "Campaign_Name"  : random.choice(CAMPAIGNS),
        "Province"       : random.choices(CANADIAN_PROVINCES, weights=PROVINCE_WEIGHTS, k=1)[0],
        "Device_Type"    : random.choices(DEVICE_TYPES, weights=DEVICE_WEIGHTS, k=1)[0],
        "Visitors"       : visitors,
        "Leads"          : leads,
        "Customers"      : customers,
        "Revenue_CAD"    : revenue,
        "Ad_Spend_CAD"   : ad_spend,
    })

# ─── Build DataFrame ────────────────────────────────────────
df = pd.DataFrame(rows)

# ─── Derived columns (pre-compute for convenience) ──────────
df["Visitor_to_Lead_Rate"]      = (df["Leads"]     / df["Visitors"]).round(4)
df["Lead_to_Customer_Rate"]     = (df["Customers"] / df["Leads"].replace(0, np.nan)).round(4).fillna(0)
df["Overall_Conversion_Rate"]   = (df["Customers"] / df["Visitors"]).round(4)
df["ROI"]                       = ((df["Revenue_CAD"] - df["Ad_Spend_CAD"]) / df["Ad_Spend_CAD"].replace(0, np.nan)).round(4).fillna(0)
df["Revenue_per_Customer_CAD"]  = (df["Revenue_CAD"] / df["Customers"].replace(0, np.nan)).round(2).fillna(0)

# ─── Sort ───────────────────────────────────────────────────
df = df.sort_values("Date").reset_index(drop=True)

# ─── Export ─────────────────────────────────────────────────
output_path = "marketing_funnel_canada.csv"
df.to_csv(output_path, index=False)

print(f"✅  Dataset generated: {output_path}")
print(f"    Rows    : {len(df):,}")
print(f"    Columns : {len(df.columns)}")
print(f"\n--- Preview ---")
print(df.head(5).to_string(index=False))
print(f"\n--- Column Dtypes ---")
print(df.dtypes)
print(f"\n--- Basic Stats ---")
print(df[["Visitors","Leads","Customers","Revenue_CAD"]].describe().round(2))
