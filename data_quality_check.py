"""
Data Quality Report — marketing_funnel_canada.csv
Run: python data_quality_check.py
"""
import pandas as pd
import numpy as np

df = pd.read_csv("marketing_funnel_canada.csv", parse_dates=["Date"])

print("=" * 62)
print("  DATA QUALITY REPORT — marketing_funnel_canada.csv")
print("=" * 62)

issues = 0

# ── 1. Shape ─────────────────────────────────────────────────
print(f"\n[1] SHAPE")
print(f"    Rows    : {len(df):,}")
print(f"    Columns : {len(df.columns)}")

# ── 2. Missing Values ─────────────────────────────────────────
print(f"\n[2] MISSING VALUES")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("    PASS — No missing values found.")
else:
    print("    FAIL — Missing values detected:")
    print(missing[missing > 0].to_string())
    issues += missing.sum()

# ── 3. Duplicate Rows ─────────────────────────────────────────
print(f"\n[3] DUPLICATE ROWS")
dupes = df.duplicated().sum()
if dupes == 0:
    print("    PASS — No duplicate rows.")
else:
    print(f"    FAIL — {dupes} duplicate rows found.")
    issues += dupes

# ── 4. Data Types ─────────────────────────────────────────────
print(f"\n[4] DATA TYPES")
print(df.dtypes.to_string())

# ── 5. Negative Values ───────────────────────────────────────
print(f"\n[5] NEGATIVE VALUES CHECK")
num_cols = ["Visitors", "Leads", "Customers", "Revenue_CAD", "Ad_Spend_CAD"]
for col in num_cols:
    neg = (df[col] < 0).sum()
    status = "PASS" if neg == 0 else "FAIL"
    print(f"    {status} — {col:<30}: {neg} negative values")
    issues += neg

# ── 6. Business Logic ─────────────────────────────────────────
print(f"\n[6] BUSINESS LOGIC VALIDATION")
leads_gt_vis  = (df["Leads"] > df["Visitors"]).sum()
custs_gt_lead = (df["Customers"] > df["Leads"]).sum()
zero_visitors = (df["Visitors"] == 0).sum()

print(f"    {'PASS' if leads_gt_vis==0 else 'FAIL'}  — Leads > Visitors     : {leads_gt_vis} rows")
print(f"    {'PASS' if custs_gt_lead==0 else 'FAIL'} — Customers > Leads    : {custs_gt_lead} rows")
print(f"    {'PASS' if zero_visitors==0 else 'WARN'} — Rows with 0 Visitors : {zero_visitors} rows")
issues += leads_gt_vis + custs_gt_lead

# ── 7. Date Range ─────────────────────────────────────────────
print(f"\n[7] DATE RANGE")
min_d = df["Date"].min().date()
max_d = df["Date"].max().date()
uniq  = df["Date"].nunique()
print(f"    Min Date     : {min_d}")
print(f"    Max Date     : {max_d}")
print(f"    Unique Dates : {uniq}")

# ── 8. Categorical Unique Values ──────────────────────────────
print(f"\n[8] CATEGORICAL COLUMNS — Unique Values")
cats = ["Traffic_Source", "Campaign_Name", "Province", "Device_Type"]
for col in cats:
    vals = sorted(df[col].unique().tolist())
    print(f"    {col:<20} ({len(vals)} unique):")
    for v in vals:
        print(f"        • {v}")

# ── 9. Numeric Statistics ─────────────────────────────────────
print(f"\n[9] NUMERIC DESCRIPTIVE STATISTICS")
print(df[["Visitors", "Leads", "Customers", "Revenue_CAD", "Ad_Spend_CAD"]].describe().round(2).to_string())

# ── 10. Conversion Rate Logic ─────────────────────────────────
print(f"\n[10] CONVERSION RATE COLUMN VALIDATION (must be 0–1)")
bad_v2l = (df["Visitor_to_Lead_Rate"]    > 1).sum()
bad_l2c = (df["Lead_to_Customer_Rate"]   > 1).sum()
bad_ocr = (df["Overall_Conversion_Rate"] > 1).sum()
print(f"    {'PASS' if bad_v2l==0 else 'FAIL'} — Visitor_to_Lead_Rate   > 1 : {bad_v2l} rows")
print(f"    {'PASS' if bad_l2c==0 else 'FAIL'} — Lead_to_Customer_Rate  > 1 : {bad_l2c} rows")
print(f"    {'PASS' if bad_ocr==0 else 'FAIL'} — Overall_Conversion_Rate> 1 : {bad_ocr} rows")
issues += bad_v2l + bad_l2c + bad_ocr

# ── Final Verdict ─────────────────────────────────────────────
print()
print("=" * 62)
if issues == 0:
    print("  VERDICT : DATA IS COMPLETELY CLEAN")
    print("  STATUS  : Ready for Python Analysis & Power BI")
else:
    print(f"  VERDICT : {issues} ISSUE(S) FOUND — Review details above")
print("=" * 62)
