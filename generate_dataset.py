"""
Canada Business Sales Dataset Generator
Generates a realistic retail/e-commerce dataset for Canadian business analytics.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# ── Seed for reproducibility ──────────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ── Constants ─────────────────────────────────────────────────────────────────
REGIONS = {
    "Ontario":             0.35,
    "Quebec":              0.22,
    "British Columbia":    0.16,
    "Alberta":             0.13,
    "Manitoba":            0.04,
    "Saskatchewan":        0.03,
    "Nova Scotia":         0.03,
    "New Brunswick":       0.02,
    "Newfoundland":        0.01,
    "Prince Edward Island":0.01,
}

PRODUCTS = {
    "Electronics": [
        ("Laptop Pro 15",          1199.99, 0.18),
        ("Wireless Earbuds",         89.99, 0.40),
        ("Mechanical Keyboard",      149.99, 0.35),
        ("4K Monitor 27in",          449.99, 0.22),
        ("Smartphone X12",           899.99, 0.15),
        ("Tablet Air 10",            499.99, 0.20),
        ("Smartwatch Series 5",      299.99, 0.30),
        ("Portable Charger 20000mAh", 49.99, 0.45),
        ("USB-C Hub 7-Port",          39.99, 0.50),
        ("Webcam HD 1080p",           79.99, 0.38),
    ],
    "Clothing": [
        ("Winter Parka Jacket",      189.99, 0.55),
        ("Running Shoes",             119.99, 0.48),
        ("Yoga Pants",                 59.99, 0.60),
        ("Flannel Shirt",              49.99, 0.55),
        ("Wool Sweater",               79.99, 0.52),
        ("Denim Jeans",                89.99, 0.50),
        ("Rain Jacket",               109.99, 0.53),
        ("Thermal Socks 3-Pack",       24.99, 0.65),
        ("Baseball Cap",               29.99, 0.62),
        ("Toque and Gloves Set",       34.99, 0.58),
    ],
    "Home & Kitchen": [
        ("Instant Pot 6Qt",           129.99, 0.35),
        ("Air Fryer XL",               99.99, 0.38),
        ("Coffee Maker Deluxe",        79.99, 0.40),
        ("Bamboo Cutting Board Set",   34.99, 0.55),
        ("Non-Stick Pan Set",          69.99, 0.45),
        ("Robot Vacuum",              349.99, 0.28),
        ("Stand Mixer",               299.99, 0.30),
        ("Knife Block Set",            89.99, 0.50),
        ("French Press 1L",            29.99, 0.60),
        ("Silicone Baking Mat",        19.99, 0.65),
    ],
    "Sports & Outdoors": [
        ("Hiking Backpack 50L",        149.99, 0.45),
        ("Yoga Mat Premium",            39.99, 0.58),
        ("Resistance Band Set",         24.99, 0.62),
        ("Camping Tent 4-Person",      249.99, 0.38),
        ("Bicycle Helmet",              79.99, 0.50),
        ("Ski Goggles Pro",             89.99, 0.48),
        ("Trekking Poles",              59.99, 0.52),
        ("Water Bottle Insulated",      34.99, 0.60),
        ("Fitness Tracker Band",        69.99, 0.42),
        ("Jump Rope Speed",             19.99, 0.65),
    ],
    "Beauty & Personal Care": [
        ("Electric Toothbrush",         69.99, 0.50),
        ("Vitamin C Serum",             44.99, 0.65),
        ("Hair Dryer Pro",              89.99, 0.45),
        ("Beard Trimmer Kit",           59.99, 0.48),
        ("Skincare Gift Set",           79.99, 0.55),
        ("Essential Oil Diffuser",      49.99, 0.52),
        ("Collagen Supplements",        34.99, 0.60),
        ("Reusable Makeup Pads",        19.99, 0.68),
        ("Jade Roller and Gua Sha",     29.99, 0.62),
        ("Nail Care Kit",               24.99, 0.65),
    ],
    "Office Supplies": [
        ("Ergonomic Chair",            399.99, 0.30),
        ("Standing Desk Converter",    249.99, 0.32),
        ("Wireless Mouse and Keyboard", 49.99, 0.45),
        ("Desk Organizer Set",          29.99, 0.58),
        ("A4 Printer Paper 500 sheets", 12.99, 0.40),
        ("Sticky Notes Bulk Pack",       9.99, 0.55),
        ("Label Maker",                 39.99, 0.48),
        ("Planner 2025",                24.99, 0.60),
        ("Mechanical Pencil Set",       14.99, 0.62),
        ("Monitor Arm Dual",           89.99, 0.40),
    ],
}

SEASONAL_DEMAND = {
    1: 0.75, 2: 0.78, 3: 0.80, 4: 0.88, 5: 0.92, 6: 0.90,
    7: 0.85, 8: 0.88, 9: 0.92, 10: 1.00, 11: 1.25, 12: 1.40,
}

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 12, 31)

def random_date(start=START_DATE, end=END_DATE):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))

N_ROWS = 800
rows   = []
order_counter = 1000

for _ in range(N_ROWS):
    order_date = random_date()
    month      = order_date.month
    demand_m   = SEASONAL_DEMAND[month]

    category = random.choices(
        list(PRODUCTS.keys()),
        weights=[0.20, 0.18, 0.17, 0.15, 0.12, 0.18],
        k=1
    )[0]
    product_name, base_price, margin = random.choice(PRODUCTS[category])

    region = random.choices(
        list(REGIONS.keys()),
        weights=list(REGIONS.values()),
        k=1
    )[0]

    base_qty = random.randint(1, 5)
    qty      = max(1, int(base_qty * demand_m + np.random.normal(0, 0.5)))

    unit_price = round(base_price * np.random.uniform(0.95, 1.05), 2)
    revenue    = round(unit_price * qty, 2)
    profit     = round(revenue * margin * np.random.uniform(0.90, 1.10), 2)

    order_id = f"CA-{order_date.year}-{str(order_counter).zfill(5)}"
    order_counter += 1

    rows.append({
        "Order_ID":     order_id,
        "Order_Date":   order_date.strftime("%Y-%m-%d"),
        "Product_Name": product_name,
        "Category":     category,
        "Region":       region,
        "Quantity":     qty,
        "Unit_Price":   unit_price,
        "Revenue":      revenue,
        "Profit":       profit,
    })

df = pd.DataFrame(rows).sort_values("Order_Date").reset_index(drop=True)

output_path = r"C:\Users\ASUS\.gemini\antigravity\scratch\canada_sales_project\canada_sales_data.csv"
df.to_csv(output_path, index=False)

print(f"Dataset generated: {len(df)} rows x {len(df.columns)} columns")
print(f"Saved to: {output_path}")
print(f"\nQuick Preview:")
print(df.head(5).to_string(index=False))
print(f"\nSummary:")
print(f"  Date Range   : {df['Order_Date'].min()} to {df['Order_Date'].max()}")
print(f"  Total Revenue: CAD ${df['Revenue'].sum():,.2f}")
print(f"  Total Profit : CAD ${df['Profit'].sum():,.2f}")
print(f"  Categories   : {df['Category'].nunique()}")
print(f"  Products     : {df['Product_Name'].nunique()}")
print(f"  Regions      : {df['Region'].nunique()}")
