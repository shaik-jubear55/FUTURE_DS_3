# -*- coding: utf-8 -*-
"""
=============================================================================
  BUSINESS SALES PERFORMANCE ANALYTICS — CANADA
  Complete Analysis Pipeline
  Project: Data Science Internship
  Author:  [Your Name]
  Date:    2024
=============================================================================

SECTIONS:
  1. Setup & Data Loading
  2. Data Cleaning & Quality Check
  3. Exploratory Data Analysis (EDA)
  4. Revenue Trend Analysis
  5. Top Products Analysis
  6. Category Performance
  7. Regional Performance
  8. Profit Margin Analysis
  9. Seasonal Analysis
  10. Export Summary
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: SETUP & DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend — saves files without opening windows
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import sys
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)

# ── Style Configuration ───────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f0f1a",
    "axes.facecolor":    "#1a1a2e",
    "axes.edgecolor":    "#444466",
    "axes.labelcolor":   "#ccccdd",
    "xtick.color":       "#aaaacc",
    "ytick.color":       "#aaaacc",
    "text.color":        "#ccccdd",
    "grid.color":        "#2a2a4a",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "figure.titlesize":  16,
    "figure.titleweight":"bold",
})

PALETTE = ["#7c3aed", "#2563eb", "#059669", "#d97706", "#dc2626", "#0891b2"]

# ── Load Data ─────────────────────────────────────────────────────────────────
df = pd.read_csv("canada_sales_data.csv")
print("=" * 60)
print("  CANADA BUSINESS SALES — DATA LOADED")
print("=" * 60)
print(f"  Shape     : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Columns   : {list(df.columns)}")
print()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: DATA CLEANING & QUALITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  SECTION 2: DATA CLEANING")
print("=" * 60)

# 2.1  Parse dates
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# 2.2  Extract time features
df["Year"]        = df["Order_Date"].dt.year
df["Month"]       = df["Order_Date"].dt.month
df["Month_Name"]  = df["Order_Date"].dt.strftime("%b")
df["Quarter"]     = df["Order_Date"].dt.quarter
df["Q_Label"]     = "Q" + df["Quarter"].astype(str) + "-" + df["Year"].astype(str)
df["Week"]        = df["Order_Date"].dt.isocalendar().week.astype(int)

# 2.3  Data type checks
df["Quantity"]   = pd.to_numeric(df["Quantity"],   errors="coerce")
df["Unit_Price"] = pd.to_numeric(df["Unit_Price"], errors="coerce")
df["Revenue"]    = pd.to_numeric(df["Revenue"],    errors="coerce")
df["Profit"]     = pd.to_numeric(df["Profit"],     errors="coerce")

# 2.4  Derived columns
df["Profit_Margin_Pct"] = (df["Profit"] / df["Revenue"] * 100).round(2)
df["Revenue_per_Unit"]  = (df["Revenue"] / df["Quantity"]).round(2)

# 2.5  Missing value report
missing = df.isnull().sum()
print("\n  Missing Values Per Column:")
print(missing[missing > 0] if missing.any() else "  [OK] No missing values found!")

# 2.6  Duplicate check
dupes = df.duplicated(subset="Order_ID").sum()
print(f"\n  Duplicate Order IDs: {dupes}")

# 2.7  Outlier flag (Revenue > 99th percentile)
rev_99 = df["Revenue"].quantile(0.99)
df["Is_Outlier"] = df["Revenue"] > rev_99
print(f"\n  Revenue Outliers (>99th pct = ${rev_99:,.2f}): {df['Is_Outlier'].sum()} rows")

# 2.8  Summary statistics
print("\n  Descriptive Statistics:")
print(df[["Quantity", "Unit_Price", "Revenue", "Profit", "Profit_Margin_Pct"]].describe().round(2))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 3: KEY BUSINESS METRICS")
print("=" * 60)

total_revenue       = df["Revenue"].sum()
total_profit        = df["Profit"].sum()
total_orders        = df["Order_ID"].nunique()
avg_order_value     = (df["Revenue"].sum() / total_orders)
overall_margin      = (total_profit / total_revenue * 100)
best_month_revenue  = df.groupby(["Year","Month"])["Revenue"].sum().idxmax()

print(f"""
  Total Orders       : {total_orders:,}
  Total Revenue      : CAD ${total_revenue:,.2f}
  Total Profit       : CAD ${total_profit:,.2f}
  Overall Margin     : {overall_margin:.1f}%
  Avg Order Value    : CAD ${avg_order_value:,.2f}
  Best Month         : {best_month_revenue[0]}-{best_month_revenue[1]:02d}
  Unique Products    : {df['Product_Name'].nunique()}
  Active Regions     : {df['Region'].nunique()}
""")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: REVENUE TREND ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  SECTION 4: REVENUE TREND ANALYSIS")
print("=" * 60)

# Monthly revenue
monthly = (
    df.groupby(["Year", "Month", "Month_Name"])
      .agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"), Orders=("Order_ID", "count"))
      .reset_index()
      .sort_values(["Year", "Month"])
)
monthly["Month_Label"] = monthly["Month_Name"] + " " + monthly["Year"].astype(str)
monthly["MoM_Change_Pct"] = monthly["Revenue"].pct_change() * 100

# Quarterly revenue
quarterly = (
    df.groupby(["Year", "Quarter", "Q_Label"])
      .agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"))
      .reset_index()
      .sort_values(["Year", "Quarter"])
)

# Year-over-Year comparison
yoy = df.groupby("Year").agg(Revenue=("Revenue","sum"), Profit=("Profit","sum"), Orders=("Order_ID","count")).reset_index()
print("\n  Year-over-Year Performance:")
print(yoy.to_string(index=False))

# ── PLOT 4.1: Monthly Revenue & Profit Trend ─────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle("📈 Revenue & Profit Trend (2023–2024)", y=1.01)

ax1 = axes[0]
ax1.plot(monthly["Month_Label"], monthly["Revenue"],  color="#7c3aed", lw=2.5, marker="o", ms=5, label="Revenue")
ax1.plot(monthly["Month_Label"], monthly["Profit"],   color="#059669", lw=2.5, marker="s", ms=5, label="Profit")
ax1.fill_between(range(len(monthly)), monthly["Revenue"], alpha=0.12, color="#7c3aed")
ax1.set_xticks(range(len(monthly)))
ax1.set_xticklabels(monthly["Month_Label"], rotation=45, ha="right", fontsize=9)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
ax1.set_ylabel("CAD (thousands)")
ax1.set_title("Monthly Revenue vs Profit")
ax1.legend()
ax1.grid(True, ls="--", alpha=0.4)

ax2 = axes[1]
colors_bar = ["#2563eb" if v >= 0 else "#dc2626" for v in monthly["MoM_Change_Pct"].fillna(0)]
ax2.bar(monthly["Month_Label"], monthly["MoM_Change_Pct"].fillna(0), color=colors_bar, alpha=0.85)
ax2.axhline(0, color="#aaaacc", lw=1, ls="--")
ax2.set_xticks(range(len(monthly)))
ax2.set_xticklabels(monthly["Month_Label"], rotation=45, ha="right", fontsize=9)
ax2.set_ylabel("Change %")
ax2.set_title("Month-over-Month Revenue Change (%)")
ax2.grid(True, ls="--", alpha=0.4, axis="y")

plt.tight_layout()
plt.savefig("plot_01_revenue_trend.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_01_revenue_trend.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: TOP PRODUCTS ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 5: TOP PRODUCTS ANALYSIS")
print("=" * 60)

product_perf = (
    df.groupby("Product_Name")
      .agg(
          Total_Revenue  = ("Revenue",  "sum"),
          Total_Profit   = ("Profit",   "sum"),
          Total_Orders   = ("Order_ID", "count"),
          Total_Qty      = ("Quantity", "sum"),
          Avg_Margin_Pct = ("Profit_Margin_Pct", "mean"),
      )
      .reset_index()
      .sort_values("Total_Revenue", ascending=False)
)
product_perf["Revenue_Rank"] = range(1, len(product_perf) + 1)

print("\n  Top 10 Products by Revenue:")
print(product_perf.head(10)[["Revenue_Rank","Product_Name","Total_Revenue","Total_Profit","Avg_Margin_Pct"]].to_string(index=False))

# ── PLOT 5.1: Top 15 Products by Revenue ─────────────────────────────────────
top15 = product_perf.head(15).sort_values("Total_Revenue")

fig, ax = plt.subplots(figsize=(14, 9))
bars = ax.barh(top15["Product_Name"], top15["Total_Revenue"], color=PALETTE[0], alpha=0.85)
ax.barh(top15["Product_Name"], top15["Total_Profit"],  color=PALETTE[2], alpha=0.85, label="Profit")
ax.set_xlabel("CAD ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.set_title("🏆 Top 15 Products — Revenue vs Profit")
ax.legend(["Revenue", "Profit"])
ax.grid(True, ls="--", alpha=0.4, axis="x")
plt.tight_layout()
plt.savefig("plot_02_top_products.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_02_top_products.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: CATEGORY PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 6: CATEGORY PERFORMANCE")
print("=" * 60)

cat_perf = (
    df.groupby("Category")
      .agg(
          Total_Revenue  = ("Revenue",  "sum"),
          Total_Profit   = ("Profit",   "sum"),
          Total_Orders   = ("Order_ID", "count"),
          Total_Qty      = ("Quantity", "sum"),
          Avg_Margin_Pct = ("Profit_Margin_Pct", "mean"),
      )
      .reset_index()
      .sort_values("Total_Revenue", ascending=False)
)
cat_perf["Revenue_Share_Pct"] = (cat_perf["Total_Revenue"] / cat_perf["Total_Revenue"].sum() * 100).round(1)

print("\n  Category Performance Summary:")
print(cat_perf.to_string(index=False))

# ── PLOT 6.1: Category Breakdown ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.suptitle("📦 Category Performance Dashboard")

# Revenue share pie
axes[0].pie(
    cat_perf["Total_Revenue"],
    labels=cat_perf["Category"],
    autopct="%1.1f%%",
    colors=PALETTE,
    startangle=140,
    pctdistance=0.75,
    textprops={"fontsize": 9, "color": "#ccccdd"},
)
axes[0].set_title("Revenue Share by Category")

# Profit margin bar
sorted_cat = cat_perf.sort_values("Avg_Margin_Pct", ascending=True)
axes[1].barh(sorted_cat["Category"], sorted_cat["Avg_Margin_Pct"], color=PALETTE[2], alpha=0.85)
axes[1].set_xlabel("Avg Profit Margin (%)")
axes[1].set_title("Average Profit Margin by Category")
axes[1].grid(True, ls="--", alpha=0.4, axis="x")

# Orders volume
axes[2].bar(cat_perf["Category"], cat_perf["Total_Orders"], color=PALETTE[1], alpha=0.85)
axes[2].set_xticklabels(cat_perf["Category"], rotation=30, ha="right", fontsize=9)
axes[2].set_ylabel("Order Count")
axes[2].set_title("Order Volume by Category")
axes[2].grid(True, ls="--", alpha=0.4, axis="y")

plt.tight_layout()
plt.savefig("plot_03_category_performance.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_03_category_performance.png")

# ── PLOT 6.2: Category Revenue Over Time (Heatmap) ───────────────────────────
cat_monthly = df.groupby(["Category", "Year", "Month"])["Revenue"].sum().reset_index()
cat_monthly["Period"] = cat_monthly["Year"].astype(str) + "-" + cat_monthly["Month"].astype(str).str.zfill(2)
cat_pivot   = cat_monthly.pivot_table(index="Category", columns="Period", values="Revenue", fill_value=0)

fig, ax = plt.subplots(figsize=(18, 6))
sns.heatmap(
    cat_pivot, ax=ax, cmap="YlOrRd",
    linewidths=0.5, linecolor="#1a1a2e",
    fmt=".0f", annot=False,
    cbar_kws={"label": "Revenue (CAD)"},
)
ax.set_title("🗓️  Category Revenue Heatmap (2023–2024)")
ax.set_xlabel("Month")
ax.set_ylabel("")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig("plot_04_category_heatmap.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_04_category_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: REGIONAL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 7: REGIONAL PERFORMANCE")
print("=" * 60)

region_perf = (
    df.groupby("Region")
      .agg(
          Total_Revenue  = ("Revenue",  "sum"),
          Total_Profit   = ("Profit",   "sum"),
          Total_Orders   = ("Order_ID", "count"),
          Avg_Order_Val  = ("Revenue",  "mean"),
          Avg_Margin_Pct = ("Profit_Margin_Pct", "mean"),
      )
      .reset_index()
      .sort_values("Total_Revenue", ascending=False)
)
region_perf["Revenue_Share_Pct"] = (region_perf["Total_Revenue"] / region_perf["Total_Revenue"].sum() * 100).round(1)

print("\n  Regional Performance Summary:")
print(region_perf.to_string(index=False))

# ── PLOT 7.1: Regional Revenue ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Regional Sales Performance")

sorted_r = region_perf.sort_values("Total_Revenue", ascending=True)
axes[0].barh(sorted_r["Region"], sorted_r["Total_Revenue"], color=PALETTE[3], alpha=0.85)
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
axes[0].set_xlabel("Total Revenue (CAD)")
axes[0].set_title("Revenue by Province")
axes[0].grid(True, ls="--", alpha=0.4, axis="x")

import matplotlib.cm as cm
n_regions = len(region_perf)
region_colors = [cm.tab10(i / n_regions) for i in range(n_regions)]
axes[1].scatter(
    region_perf["Total_Revenue"],
    region_perf["Avg_Margin_Pct"],
    s=region_perf["Total_Orders"] * 3,
    c=region_colors,
    alpha=0.85, edgecolors="white", lw=0.5
)
for _, row in region_perf.iterrows():
    axes[1].annotate(
        row["Region"].split()[0],
        (row["Total_Revenue"], row["Avg_Margin_Pct"]),
        fontsize=8, ha="center", va="bottom", color="#ccccdd"
    )
axes[1].set_xlabel("Total Revenue (CAD)")
axes[1].set_ylabel("Avg Profit Margin (%)")
axes[1].set_title("Revenue vs Margin (bubble = order count)")
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
axes[1].grid(True, ls="--", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_05_regional_performance.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_05_regional_performance.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: SEASONAL ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 8: SEASONAL ANALYSIS")
print("=" * 60)

# Average revenue per month (across both years)
seasonal = df.groupby(["Month", "Month_Name"])["Revenue"].mean().reset_index().sort_values("Month")

# Quarter comparison
qtr = df.groupby(["Year", "Quarter"]).agg(Revenue=("Revenue","sum"), Profit=("Profit","sum")).reset_index()
qtr["Quarter_Label"] = "Q" + qtr["Quarter"].astype(str)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("📅 Seasonal Sales Patterns")

# Monthly avg
axes[0].bar(seasonal["Month_Name"], seasonal["Revenue"], color=PALETTE, alpha=0.85)
axes[0].set_ylabel("Avg Revenue per Order (CAD)")
axes[0].set_title("Average Revenue by Month")
axes[0].grid(True, ls="--", alpha=0.4, axis="y")

# Quarterly grouped bar
qtr_2023 = qtr[qtr["Year"] == 2023]
qtr_2024 = qtr[qtr["Year"] == 2024]
x = np.arange(4)
w = 0.35
axes[1].bar(x - w/2, qtr_2023["Revenue"], w, label="2023", color=PALETTE[0], alpha=0.85)
axes[1].bar(x + w/2, qtr_2024["Revenue"], w, label="2024", color=PALETTE[1], alpha=0.85)
axes[1].set_xticks(x)
axes[1].set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}K"))
axes[1].set_ylabel("Revenue (CAD)")
axes[1].set_title("Quarterly Revenue: 2023 vs 2024")
axes[1].legend()
axes[1].grid(True, ls="--", alpha=0.4, axis="y")

plt.tight_layout()
plt.savefig("plot_06_seasonal_analysis.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_06_seasonal_analysis.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: PROFIT MARGIN DEEP DIVE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 9: PROFIT MARGIN ANALYSIS")
print("=" * 60)

# Category x Region margin matrix
margin_matrix = df.pivot_table(
    values="Profit_Margin_Pct",
    index="Category",
    columns="Region",
    aggfunc="mean"
).round(1)

print("\n  Profit Margin % Matrix (Category × Region):")
print(margin_matrix.to_string())

fig, ax = plt.subplots(figsize=(14, 6))
sns.heatmap(
    margin_matrix, ax=ax, cmap="RdYlGn",
    annot=True, fmt=".1f",
    linewidths=0.5, linecolor="#0f0f1a",
    cbar_kws={"label": "Profit Margin (%)"},
    annot_kws={"size": 9},
)
ax.set_title("💹 Profit Margin % — Category × Region")
plt.xticks(rotation=30, ha="right", fontsize=9)
plt.tight_layout()
plt.savefig("plot_07_margin_heatmap.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
pass  # plt.show() disabled (Agg backend)
print("  [SAVED] plot_07_margin_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10: EXPORT SUMMARY TABLES
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 10: EXPORTING SUMMARY TABLES")
print("=" * 60)

with pd.ExcelWriter("canada_sales_summary.xlsx", engine="openpyxl") as writer:
    df.to_excel(writer,            sheet_name="Raw Data",         index=False)
    monthly.to_excel(writer,       sheet_name="Monthly Trend",    index=False)
    quarterly.to_excel(writer,     sheet_name="Quarterly Trend",  index=False)
    product_perf.to_excel(writer,  sheet_name="Product Perf",     index=False)
    cat_perf.to_excel(writer,      sheet_name="Category Perf",    index=False)
    region_perf.to_excel(writer,   sheet_name="Region Perf",      index=False)

print("\n  [SAVED] Excel summary: canada_sales_summary.xlsx")
print("\n  All plots saved successfully!")
print("\n" + "=" * 60)
print("  ANALYSIS COMPLETE")
print("=" * 60)
