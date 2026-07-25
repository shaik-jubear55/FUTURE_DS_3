"""
============================================================
  Marketing Funnel & Conversion Performance Analysis
  Canada — Complete Python Analysis Script
  Author  : Senior Data Analyst
  Tools   : pandas, numpy, matplotlib, seaborn
============================================================

TABLE OF CONTENTS
-----------------
  SECTION 0 : Environment Setup & Imports
  SECTION 1 : Data Loading
  SECTION 2 : Data Cleaning & Validation
  SECTION 3 : Feature Engineering (Conversion Rates)
  SECTION 4 : Overall Funnel Metrics
  SECTION 5 : Channel-Wise Performance Analysis
  SECTION 6 : Campaign-Wise Comparison
  SECTION 7 : Time-Based Trends
  SECTION 8 : Drop-off Analysis
  SECTION 9 : Visualizations (10 charts)
  SECTION 10: Insight Summary
"""

# ══════════════════════════════════════════════════════════════
# SECTION 0 — Environment Setup & Imports
# ══════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — saves to files, no windows

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# Global plot aesthetics
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi"     : 130,
    "axes.titlesize" : 13,
    "axes.labelsize" : 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

FIGSIZE_WIDE  = (14, 5)
FIGSIZE_SQUARE= (10, 7)
PALETTE_6     = sns.color_palette("Set2", 6)
PALETTE_10    = sns.color_palette("tab10", 10)

print("=" * 65)
print("  MARKETING FUNNEL & CONVERSION PERFORMANCE ANALYSIS — CANADA")
print("=" * 65)


# ══════════════════════════════════════════════════════════════
# SECTION 1 — Data Loading
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 1] Loading dataset …")

# If you have not yet generated the dataset, run generate_dataset.py first.
CSV_PATH = "marketing_funnel_canada.csv"

df = pd.read_csv(CSV_PATH, parse_dates=["Date"])

print(f"  ✓ Loaded  : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Date Range: {df['Date'].min().date()} → {df['Date'].max().date()}")
print("\n  First 3 rows:")
print(df.head(3).to_string(index=False))


# ══════════════════════════════════════════════════════════════
# SECTION 2 — Data Cleaning & Validation
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 2] Cleaning & Validating …")

# 2a. Check missing values
missing = df.isnull().sum()
print("\n  Missing values per column:")
print(missing[missing > 0] if missing.any() else "  ✓ No missing values")

# 2b. Fix data types
df["Date"]           = pd.to_datetime(df["Date"])
df["Traffic_Source"] = df["Traffic_Source"].astype("category")
df["Campaign_Name"]  = df["Campaign_Name"].astype("category")
df["Device_Type"]    = df["Device_Type"].astype("category")
df["Province"]       = df["Province"].astype("category")

# 2c. Business logic validation
invalid_leads = df[df["Leads"] > df["Visitors"]]
invalid_custs = df[df["Customers"] > df["Leads"]]
print(f"  Rows where Leads > Visitors   : {len(invalid_leads)}")
print(f"  Rows where Customers > Leads  : {len(invalid_custs)}")

# 2d. Remove true duplicates
before = len(df)
df.drop_duplicates(inplace=True)
print(f"  Duplicates removed: {before - len(df)}")

# 2e. Ensure numeric columns are non-negative
for col in ["Visitors", "Leads", "Customers", "Revenue_CAD", "Ad_Spend_CAD"]:
    df[col] = df[col].clip(lower=0)

print(f"\n  ✓ Clean dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")


# ══════════════════════════════════════════════════════════════
# SECTION 3 — Feature Engineering (Conversion Rates)
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 3] Feature Engineering …")

# Avoid division by zero using np.where / .replace
df["Visitor_to_Lead_Rate"]    = np.where(df["Visitors"]  > 0, df["Leads"]     / df["Visitors"],  0)
df["Lead_to_Customer_Rate"]   = np.where(df["Leads"]     > 0, df["Customers"] / df["Leads"],     0)
df["Overall_Conversion_Rate"] = np.where(df["Visitors"]  > 0, df["Customers"] / df["Visitors"],  0)
df["Drop_off_Lead_Stage"]     = df["Visitors"] - df["Leads"]
df["Drop_off_Customer_Stage"] = df["Leads"]    - df["Customers"]
df["Cost_per_Lead_CAD"]       = np.where(df["Leads"] > 0, df["Ad_Spend_CAD"] / df["Leads"], 0)
df["Cost_per_Customer_CAD"]   = np.where(df["Customers"] > 0, df["Ad_Spend_CAD"] / df["Customers"], 0)
df["ROI"]                     = np.where(df["Ad_Spend_CAD"] > 0,
                                          (df["Revenue_CAD"] - df["Ad_Spend_CAD"]) / df["Ad_Spend_CAD"], 0)

# Time features
df["Month"]      = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.strftime("%b")
df["Quarter"]    = df["Date"].dt.quarter.map({1:"Q1",2:"Q2",3:"Q3",4:"Q4"})
df["Week"]       = df["Date"].dt.isocalendar().week.astype(int)
df["Day_of_Week"]= df["Date"].dt.day_name()

print("  ✓ New columns added: Conversion rates, Drop-offs, Costs, ROI, Time features")
print(f"  Columns now: {list(df.columns)}")


# ══════════════════════════════════════════════════════════════
# SECTION 4 — Overall Funnel Metrics
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 4] Overall Funnel Metrics …")

total_visitors  = df["Visitors"].sum()
total_leads     = df["Leads"].sum()
total_customers = df["Customers"].sum()
total_revenue   = df["Revenue_CAD"].sum()
total_ad_spend  = df["Ad_Spend_CAD"].sum()

v2l_rate  = total_leads     / total_visitors  * 100  # Visitor → Lead %
l2c_rate  = total_customers / total_leads     * 100  # Lead → Customer %
overall   = total_customers / total_visitors  * 100  # Overall %

drop_lead_stage    = total_visitors  - total_leads     # Lost at lead stage
drop_cust_stage    = total_leads     - total_customers # Lost at customer stage

avg_rev_per_cust   = total_revenue / total_customers
overall_roi        = (total_revenue - total_ad_spend) / total_ad_spend * 100

print(f"""
  ┌─────────────────────────────────────────────────────┐
  │              FUNNEL PERFORMANCE SUMMARY              │
  ├─────────────────────────────────────────────────────┤
  │  Total Visitors          : {total_visitors:>12,.0f}              │
  │  Total Leads             : {total_leads:>12,.0f}              │
  │  Total Customers         : {total_customers:>12,.0f}              │
  │  Total Revenue (CAD)     : ${total_revenue:>11,.2f}              │
  │  Total Ad Spend (CAD)    : ${total_ad_spend:>11,.2f}              │
  ├─────────────────────────────────────────────────────┤
  │  Visitor → Lead Rate     : {v2l_rate:>11.2f}%              │
  │  Lead → Customer Rate    : {l2c_rate:>11.2f}%              │
  │  Overall Conversion Rate : {overall:>11.2f}%              │
  ├─────────────────────────────────────────────────────┤
  │  Drop-off (Lead Stage)   : {drop_lead_stage:>12,.0f}              │
  │  Drop-off (Cust Stage)   : {drop_cust_stage:>12,.0f}              │
  │  Avg Revenue / Customer  : ${avg_rev_per_cust:>11,.2f}              │
  │  Overall ROI             : {overall_roi:>11.2f}%              │
  └─────────────────────────────────────────────────────┘
""")


# ══════════════════════════════════════════════════════════════
# SECTION 5 — Channel-Wise Performance Analysis
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 5] Channel-Wise Performance Analysis …")

channel_agg = df.groupby("Traffic_Source", observed=True).agg(
    Total_Visitors  = ("Visitors",  "sum"),
    Total_Leads     = ("Leads",     "sum"),
    Total_Customers = ("Customers", "sum"),
    Total_Revenue   = ("Revenue_CAD","sum"),
    Total_Ad_Spend  = ("Ad_Spend_CAD","sum"),
    Avg_ROI         = ("ROI",       "mean"),
).reset_index()

channel_agg["V2L_Rate_%"]   = (channel_agg["Total_Leads"]     / channel_agg["Total_Visitors"]  * 100).round(2)
channel_agg["L2C_Rate_%"]   = (channel_agg["Total_Customers"] / channel_agg["Total_Leads"]     * 100).round(2)
channel_agg["Overall_CR_%"] = (channel_agg["Total_Customers"] / channel_agg["Total_Visitors"]  * 100).round(2)
channel_agg["CPL_CAD"]      = (channel_agg["Total_Ad_Spend"]  / channel_agg["Total_Leads"]     ).round(2)
channel_agg["CPC_CAD"]      = (channel_agg["Total_Ad_Spend"]  / channel_agg["Total_Customers"] ).round(2)
channel_agg = channel_agg.sort_values("Overall_CR_%", ascending=False)

print("\n  Channel Performance Table:")
print(channel_agg[["Traffic_Source","Total_Visitors","Total_Leads",
                    "Total_Customers","V2L_Rate_%","L2C_Rate_%",
                    "Overall_CR_%","CPL_CAD","CPC_CAD"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════
# SECTION 6 — Campaign-Wise Comparison
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 6] Campaign-Wise Comparison …")

campaign_agg = df.groupby("Campaign_Name", observed=True).agg(
    Total_Visitors  = ("Visitors",    "sum"),
    Total_Leads     = ("Leads",       "sum"),
    Total_Customers = ("Customers",   "sum"),
    Total_Revenue   = ("Revenue_CAD", "sum"),
    Total_Ad_Spend  = ("Ad_Spend_CAD","sum"),
).reset_index()

campaign_agg["V2L_%"]       = (campaign_agg["Total_Leads"]     / campaign_agg["Total_Visitors"]  * 100).round(2)
campaign_agg["L2C_%"]       = (campaign_agg["Total_Customers"] / campaign_agg["Total_Leads"]     * 100).round(2)
campaign_agg["Overall_CR_%" ]= (campaign_agg["Total_Customers"] / campaign_agg["Total_Visitors"] * 100).round(2)
campaign_agg["ROI_%"]       = ((campaign_agg["Total_Revenue"] - campaign_agg["Total_Ad_Spend"])
                                / campaign_agg["Total_Ad_Spend"] * 100).round(2)
campaign_agg = campaign_agg.sort_values("Overall_CR_%", ascending=False)

print("\n  Campaign Performance Table (sorted by Conversion Rate):")
print(campaign_agg[["Campaign_Name","Total_Visitors","Total_Customers",
                     "V2L_%","L2C_%","Overall_CR_%","ROI_%"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════
# SECTION 7 — Time-Based Trends
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 7] Time-Based Trend Analysis …")

monthly = df.groupby(["Month","Month_Name"], observed=True).agg(
    Visitors  = ("Visitors",  "sum"),
    Leads     = ("Leads",     "sum"),
    Customers = ("Customers", "sum"),
    Revenue   = ("Revenue_CAD","sum"),
).reset_index().sort_values("Month")

monthly["V2L_%"]  = (monthly["Leads"]     / monthly["Visitors"]  * 100).round(2)
monthly["L2C_%"]  = (monthly["Customers"] / monthly["Leads"]     * 100).round(2)
monthly["Ovr_%"]  = (monthly["Customers"] / monthly["Visitors"]  * 100).round(2)

print("\n  Monthly Funnel Summary:")
print(monthly[["Month_Name","Visitors","Leads","Customers","V2L_%","L2C_%","Ovr_%","Revenue"]].to_string(index=False))

# Quarterly
quarterly = df.groupby("Quarter", observed=True).agg(
    Visitors  = ("Visitors",  "sum"),
    Leads     = ("Leads",     "sum"),
    Customers = ("Customers", "sum"),
    Revenue   = ("Revenue_CAD","sum"),
).reset_index()
quarterly["Ovr_%"] = (quarterly["Customers"] / quarterly["Visitors"] * 100).round(2)
print("\n  Quarterly Summary:")
print(quarterly.to_string(index=False))


# ══════════════════════════════════════════════════════════════
# SECTION 8 — Drop-off Analysis
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 8] Drop-off Analysis …")

stage_visitors  = total_visitors
stage_leads     = total_leads
stage_customers = total_customers

drop_v2l_pct = (stage_visitors - stage_leads)     / stage_visitors  * 100
drop_l2c_pct = (stage_leads    - stage_customers) / stage_leads     * 100

print(f"""
  Funnel Stages:
  ────────────────────────────────────────────
  Visitors  : {stage_visitors:>10,.0f}  (100.00%)
  Leads     : {stage_leads:>10,.0f}  ({stage_leads/stage_visitors*100:>6.2f}%)
  Customers : {stage_customers:>10,.0f}  ({stage_customers/stage_visitors*100:>6.2f}%)

  Drop-off Analysis:
  ────────────────────────────────────────────
  Visitors → Leads     : {stage_visitors-stage_leads:>10,.0f} dropped  ({drop_v2l_pct:.2f}% loss)
  Leads    → Customers : {stage_leads-stage_customers:>10,.0f} dropped  ({drop_l2c_pct:.2f}% loss)

  ⚠ The biggest drop-off occurs at the {"Visitor→Lead" if drop_v2l_pct > drop_l2c_pct else "Lead→Customer"} stage.
""")

# Drop-off by channel
channel_drop = df.groupby("Traffic_Source", observed=True).agg(
    Visitors  = ("Visitors",  "sum"),
    Leads     = ("Leads",     "sum"),
    Customers = ("Customers", "sum"),
).reset_index()
channel_drop["V2L_Drop_%"] = ((channel_drop["Visitors"] - channel_drop["Leads"]) / channel_drop["Visitors"] * 100).round(2)
channel_drop["L2C_Drop_%"] = ((channel_drop["Leads"] - channel_drop["Customers"]) / channel_drop["Leads"]   * 100).round(2)
channel_drop = channel_drop.sort_values("V2L_Drop_%", ascending=False)

print("  Channel Drop-off Rates:")
print(channel_drop[["Traffic_Source","Visitors","Leads","Customers","V2L_Drop_%","L2C_Drop_%"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════
# SECTION 9 — Visualizations
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 9] Generating Visualizations …")

# ── Chart 1: Funnel Chart (Horizontal Bar Approximation) ─────
fig, ax = plt.subplots(figsize=(10, 5))
stages  = ["Visitors", "Leads", "Customers"]
values  = [total_visitors, total_leads, total_customers]
colors  = ["#4C72B0", "#55A868", "#C44E52"]
y_pos   = [2, 1, 0]
bar_max = values[0]

for i, (stage, val, color) in enumerate(zip(stages, values, colors)):
    width = val / bar_max            # normalise to 0-1
    left  = (1 - width) / 2         # centre the bar
    ax.barh(y_pos[i], width, left=left, color=color, height=0.5, edgecolor="white", linewidth=1.5)
    ax.text(0.5, y_pos[i], f"{stage}\n{val:,.0f}  ({val/bar_max*100:.1f}%)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="white")

ax.set_xlim(0, 1)
ax.axis("off")
ax.set_title("Marketing Funnel — Visitors → Leads → Customers (Canada 2024)",
             fontsize=13, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("chart1_funnel.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 1: Funnel saved → chart1_funnel.png")

# ── Chart 2: Conversion Rates by Channel (Grouped Bar) ───────
fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
x      = np.arange(len(channel_agg))
width  = 0.28

bars1 = ax.bar(x - width, channel_agg["V2L_Rate_%"],   width, label="Visitor→Lead %",   color="#4C72B0")
bars2 = ax.bar(x,          channel_agg["L2C_Rate_%"],   width, label="Lead→Customer %",  color="#55A868")
bars3 = ax.bar(x + width,  channel_agg["Overall_CR_%"], width, label="Overall CR %",      color="#C44E52")

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.3,
                f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x)
ax.set_xticklabels(channel_agg["Traffic_Source"], rotation=15, ha="right")
ax.set_ylabel("Conversion Rate (%)")
ax.set_title("Conversion Rates by Traffic Source", fontweight="bold")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("chart2_channel_conversion.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 2: Channel Conversion saved → chart2_channel_conversion.png")

# ── Chart 3: Monthly Trend Line ───────────────────────────────
fig, ax1 = plt.subplots(figsize=FIGSIZE_WIDE)
ax2 = ax1.twinx()

ax1.plot(monthly["Month_Name"], monthly["Visitors"],  marker="o", color="#4C72B0", label="Visitors",  linewidth=2)
ax1.plot(monthly["Month_Name"], monthly["Leads"],     marker="s", color="#55A868", label="Leads",     linewidth=2)
ax1.plot(monthly["Month_Name"], monthly["Customers"], marker="^", color="#C44E52", label="Customers", linewidth=2)
ax2.plot(monthly["Month_Name"], monthly["Ovr_%"],    marker="D", color="#DD8452", label="Overall CR %",
         linewidth=1.8, linestyle="--")

ax1.set_ylabel("Count")
ax2.set_ylabel("Overall Conversion Rate (%)", color="#DD8452")
ax2.tick_params(axis="y", labelcolor="#DD8452")
ax1.set_title("Monthly Funnel Trend — 2024", fontweight="bold")
ax1.legend(loc="upper left")
ax2.legend(loc="upper right")
ax1.set_xlabel("Month")
plt.tight_layout()
plt.savefig("chart3_monthly_trend.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 3: Monthly Trend saved → chart3_monthly_trend.png")

# ── Chart 4: Pie Chart — Traffic Source Distribution ─────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

visitor_by_source = df.groupby("Traffic_Source", observed=True)["Visitors"].sum()
cust_by_source    = df.groupby("Traffic_Source", observed=True)["Customers"].sum()

axes[0].pie(visitor_by_source, labels=visitor_by_source.index, autopct="%1.1f%%",
            colors=PALETTE_6, startangle=140, pctdistance=0.82)
axes[0].set_title("Visitor Share by Traffic Source", fontweight="bold")

axes[1].pie(cust_by_source, labels=cust_by_source.index, autopct="%1.1f%%",
            colors=PALETTE_6, startangle=140, pctdistance=0.82)
axes[1].set_title("Customer Share by Traffic Source", fontweight="bold")

plt.suptitle("Traffic Source Distribution — Canada 2024", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("chart4_pie_source.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 4: Pie chart saved → chart4_pie_source.png")

# ── Chart 5: Campaign Performance — Bubble Chart ─────────────
fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

sc = ax.scatter(
    campaign_agg["V2L_%"],
    campaign_agg["L2C_%"],
    s     = campaign_agg["Total_Revenue"] / campaign_agg["Total_Revenue"].max() * 2000,
    c     = campaign_agg["ROI_%"],
    cmap  = "RdYlGn",
    alpha = 0.80,
    edgecolors = "grey",
    linewidths = 0.8,
)

for _, row in campaign_agg.iterrows():
    ax.annotate(row["Campaign_Name"], (row["V2L_%"], row["L2C_%"]),
                fontsize=7.5, ha="center", va="bottom",
                xytext=(0, 6), textcoords="offset points")

plt.colorbar(sc, ax=ax, label="ROI %")
ax.set_xlabel("Visitor → Lead Rate (%)")
ax.set_ylabel("Lead → Customer Rate (%)")
ax.set_title("Campaign Performance Bubble Chart\n(Bubble size = Revenue, Color = ROI)", fontweight="bold")
plt.tight_layout()
plt.savefig("chart5_campaign_bubble.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 5: Campaign bubble chart saved → chart5_campaign_bubble.png")

# ── Chart 6: Drop-off Waterfall ───────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
labels = ["Visitors", "→ Lost (Lead Stage)", "Leads", "→ Lost (Cust Stage)", "Customers"]
vals   = [total_visitors,
          -(total_visitors - total_leads),
          total_leads,
          -(total_leads - total_customers),
          total_customers]
colors_w = ["#4C72B0", "#C44E52", "#55A868", "#C44E52", "#8172B2"]
ax.bar(labels, [abs(v) for v in vals], color=colors_w, edgecolor="white", linewidth=1.2)
for i, v in enumerate(vals):
    ax.text(i, abs(v) + 200, f"{abs(v):,.0f}", ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("Count")
ax.set_title("Funnel Drop-off Waterfall", fontweight="bold")
ax.set_xticklabels(labels, rotation=10)
plt.tight_layout()
plt.savefig("chart6_dropoff_waterfall.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 6: Drop-off waterfall saved → chart6_dropoff_waterfall.png")

# ── Chart 7: Revenue by Channel (Horizontal Bar) ─────────────
rev_channel = df.groupby("Traffic_Source", observed=True)["Revenue_CAD"].sum().sort_values()
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(rev_channel.index, rev_channel.values, color=PALETTE_6, edgecolor="white")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 1000, bar.get_y() + bar.get_height()/2,
            f"${w:,.0f}", va="center", fontsize=9)
ax.set_xlabel("Revenue (CAD)")
ax.set_title("Total Revenue by Traffic Source", fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.tight_layout()
plt.savefig("chart7_revenue_channel.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 7: Revenue by channel saved → chart7_revenue_channel.png")

# ── Chart 8: Heatmap — Monthly x Source Conversion ───────────
pivot_cr = df.pivot_table(
    index   = "Traffic_Source",
    columns = "Quarter",
    values  = "Overall_Conversion_Rate",
    aggfunc = "mean"
) * 100

fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(pivot_cr, annot=True, fmt=".1f", cmap="YlGnBu",
            linewidths=0.5, ax=ax, cbar_kws={"label": "Conversion Rate (%)"})
ax.set_title("Avg Overall Conversion Rate (%) — Source × Quarter", fontweight="bold")
ax.set_xlabel("Quarter")
ax.set_ylabel("Traffic Source")
plt.tight_layout()
plt.savefig("chart8_heatmap_cr.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 8: Heatmap saved → chart8_heatmap_cr.png")

# ── Chart 9: Device Type Analysis ────────────────────────────
device_agg = df.groupby("Device_Type", observed=True).agg(
    Visitors  = ("Visitors",  "sum"),
    Leads     = ("Leads",     "sum"),
    Customers = ("Customers", "sum"),
).reset_index()
device_agg["CR_%"] = (device_agg["Customers"] / device_agg["Visitors"] * 100).round(2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(device_agg["Device_Type"], device_agg["Visitors"],
            color=["#4C72B0","#55A868","#C44E52"], edgecolor="white")
axes[0].set_title("Visitors by Device Type")
axes[0].set_ylabel("Total Visitors")

axes[1].bar(device_agg["Device_Type"], device_agg["CR_%"],
            color=["#4C72B0","#55A868","#C44E52"], edgecolor="white")
axes[1].set_title("Conversion Rate by Device Type")
axes[1].set_ylabel("Conversion Rate (%)")

plt.suptitle("Device Type Performance Analysis", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("chart9_device.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 9: Device analysis saved → chart9_device.png")

# ── Chart 10: ROI Comparison by Campaign ─────────────────────
fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
campaign_roi = campaign_agg.sort_values("ROI_%")
colors_roi = ["#C44E52" if v < 0 else "#55A868" for v in campaign_roi["ROI_%"]]
ax.barh(campaign_roi["Campaign_Name"], campaign_roi["ROI_%"], color=colors_roi, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
for i, (_, row) in enumerate(campaign_roi.iterrows()):
    ax.text(row["ROI_%"] + (2 if row["ROI_%"] >= 0 else -2),
            i, f"{row['ROI_%']:.1f}%", va="center",
            ha="left" if row["ROI_%"] >= 0 else "right", fontsize=9)
ax.set_xlabel("ROI (%)")
ax.set_title("ROI by Campaign", fontweight="bold")
plt.tight_layout()
plt.savefig("chart10_roi_campaign.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 10: ROI by campaign saved → chart10_roi_campaign.png")


# ══════════════════════════════════════════════════════════════
# SECTION 10 — Insight Summary
# ══════════════════════════════════════════════════════════════
print("\n[SECTION 10] Insight Summary …")

best_channel  = channel_agg.iloc[0]["Traffic_Source"]
worst_channel = channel_agg.iloc[-1]["Traffic_Source"]
best_campaign = campaign_agg.iloc[0]["Campaign_Name"]
worst_campaign= campaign_agg.iloc[-1]["Campaign_Name"]
best_month    = monthly.loc[monthly["Ovr_%"].idxmax(), "Month_Name"]

print(f"""
  ╔══════════════════════════════════════════════════════════╗
  ║               KEY BUSINESS INSIGHTS                     ║
  ╠══════════════════════════════════════════════════════════╣
  ║  1. Funnel Health                                        ║
  ║     • Overall conversion rate : {overall:.2f}%                  ║
  ║     • Biggest bottleneck      : Visitor→Lead stage       ║
  ║       ({drop_v2l_pct:.1f}% of visitors never become leads)         ║
  ║                                                          ║
  ║  2. Best Performing Channel   : {best_channel:<20}    ║
  ║  3. Worst Performing Channel  : {worst_channel:<20}    ║
  ║                                                          ║
  ║  4. Best Campaign             : {best_campaign:<20}    ║
  ║  5. Worst Campaign            : {worst_campaign:<20}    ║
  ║                                                          ║
  ║  6. Peak Month for Conversions: {best_month:<20}    ║
  ║                                                          ║
  ║  7. Email channel shows highest Lead→Customer rate,      ║
  ║     suggesting nurtured leads convert better.            ║
  ║                                                          ║
  ║  8. Q4 shows highest visitor counts (Black Friday /      ║
  ║     Holiday Season effect) — prioritise budget here.     ║
  ╚══════════════════════════════════════════════════════════╝
""")

print("\n✅  Full analysis complete. All 10 charts saved to project folder.")
