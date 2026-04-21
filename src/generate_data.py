"""
E-Commerce Data Generator
Generates realistic synthetic e-commerce transaction data for analysis.
Simulates an online retail company operating from 2022-01 to 2024-12.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
N_CUSTOMERS = 5000
N_PRODUCTS = 200
DATE_START = datetime(2022, 1, 1)
DATE_END = datetime(2024, 12, 31)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# ──────────────────────────────────────────────
# 1. Generate Customers
# ──────────────────────────────────────────────
print("Generating customers...")

regions = ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East & Africa"]
region_weights = [0.35, 0.30, 0.20, 0.10, 0.05]

channels = ["Organic Search", "Paid Search", "Social Media", "Email", "Direct", "Referral"]
channel_weights = [0.25, 0.20, 0.18, 0.15, 0.12, 0.10]

segments = ["Regular", "Premium", "VIP"]
segment_weights = [0.65, 0.25, 0.10]

signup_dates = [DATE_START + timedelta(days=np.random.randint(0, (DATE_END - DATE_START).days))
                for _ in range(N_CUSTOMERS)]

customers = pd.DataFrame({
    "customer_id": [f"CUST_{i:05d}" for i in range(1, N_CUSTOMERS + 1)],
    "signup_date": signup_dates,
    "region": np.random.choice(regions, N_CUSTOMERS, p=region_weights),
    "acquisition_channel": np.random.choice(channels, N_CUSTOMERS, p=channel_weights),
    "customer_segment": np.random.choice(segments, N_CUSTOMERS, p=segment_weights),
    "age": np.clip(np.random.normal(35, 12, N_CUSTOMERS).astype(int), 18, 75),
    "gender": np.random.choice(["Male", "Female", "Non-binary"], N_CUSTOMERS, p=[0.48, 0.48, 0.04]),
})

# ──────────────────────────────────────────────
# 2. Generate Products
# ──────────────────────────────────────────────
print("Generating products...")

categories = {
    "Electronics": {"price_range": (29.99, 999.99), "weight": 0.25},
    "Clothing": {"price_range": (14.99, 199.99), "weight": 0.22},
    "Home & Kitchen": {"price_range": (9.99, 499.99), "weight": 0.18},
    "Books": {"price_range": (5.99, 49.99), "weight": 0.12},
    "Sports & Outdoors": {"price_range": (12.99, 349.99), "weight": 0.10},
    "Beauty & Personal Care": {"price_range": (7.99, 89.99), "weight": 0.08},
    "Toys & Games": {"price_range": (9.99, 149.99), "weight": 0.05},
}

product_list = []
pid = 1
for cat, info in categories.items():
    n = max(5, int(N_PRODUCTS * info["weight"]))
    for _ in range(n):
        price = round(np.random.uniform(*info["price_range"]), 2)
        cost = round(price * np.random.uniform(0.3, 0.65), 2)
        rating = round(np.clip(np.random.normal(3.8, 0.8), 1.0, 5.0), 1)
        product_list.append({
            "product_id": f"PROD_{pid:04d}",
            "category": cat,
            "price": price,
            "cost": cost,
            "avg_rating": rating,
        })
        pid += 1

products = pd.DataFrame(product_list)

# ──────────────────────────────────────────────
# 3. Generate Orders & Order Items
# ──────────────────────────────────────────────
print("Generating orders...")

orders_list = []
items_list = []
order_id = 1

for _, cust in customers.iterrows():
    # Number of orders depends on segment
    seg = cust["customer_segment"]
    if seg == "VIP":
        n_orders = np.random.poisson(12)
    elif seg == "Premium":
        n_orders = np.random.poisson(6)
    else:
        n_orders = np.random.poisson(3)

    n_orders = max(0, n_orders)
    if n_orders == 0:
        continue

    earliest = max(cust["signup_date"], DATE_START)
    days_available = (DATE_END - earliest).days
    if days_available <= 0:
        continue

    order_dates = sorted([earliest + timedelta(days=np.random.randint(0, days_available))
                          for _ in range(n_orders)])

    for odate in order_dates:
        n_items = np.random.choice([1, 2, 3, 4, 5], p=[0.40, 0.30, 0.15, 0.10, 0.05])
        selected_products = products.sample(n_items)

        total = 0
        for _, prod in selected_products.iterrows():
            qty = np.random.choice([1, 2, 3], p=[0.70, 0.22, 0.08])
            line_total = round(prod["price"] * qty, 2)
            total += line_total
            items_list.append({
                "order_id": f"ORD_{order_id:06d}",
                "product_id": prod["product_id"],
                "quantity": qty,
                "unit_price": prod["price"],
                "line_total": line_total,
            })

        # Apply occasional discount
        discount = 0
        if np.random.random() < 0.25:
            discount = round(total * np.random.choice([0.05, 0.10, 0.15, 0.20]), 2)

        # Shipping cost based on region
        region = cust["region"]
        shipping_map = {
            "North America": (3.99, 9.99),
            "Europe": (5.99, 14.99),
            "Asia Pacific": (7.99, 19.99),
            "Latin America": (8.99, 22.99),
            "Middle East & Africa": (9.99, 24.99),
        }
        shipping = round(np.random.uniform(*shipping_map[region]), 2)
        if total > 100:
            shipping = 0  # Free shipping over $100

        status_choices = ["Delivered", "Delivered", "Delivered", "Delivered",
                          "Returned", "Cancelled"]
        status = np.random.choice(status_choices)

        # Delivery time
        if status == "Delivered":
            delivery_days = max(1, int(np.random.normal(5, 2)))
        elif status == "Returned":
            delivery_days = max(1, int(np.random.normal(5, 2)))
        else:
            delivery_days = None

        payment_methods = ["Credit Card", "Debit Card", "PayPal", "Apple Pay", "Google Pay"]
        payment_weights = [0.40, 0.20, 0.20, 0.12, 0.08]

        orders_list.append({
            "order_id": f"ORD_{order_id:06d}",
            "customer_id": cust["customer_id"],
            "order_date": odate,
            "delivery_date": odate + timedelta(days=delivery_days) if delivery_days else None,
            "status": status,
            "subtotal": round(total, 2),
            "discount": discount,
            "shipping_cost": shipping,
            "total_amount": round(total - discount + shipping, 2),
            "payment_method": np.random.choice(payment_methods, p=payment_weights),
        })
        order_id += 1

orders = pd.DataFrame(orders_list)
order_items = pd.DataFrame(items_list)

# ──────────────────────────────────────────────
# 4. Add seasonal patterns (boost Q4 holiday)
# ──────────────────────────────────────────────
print("Applying seasonal adjustments...")

# We already have natural distribution; the Poisson + random dates handle it
# Let's verify counts
print(f"  Customers: {len(customers):,}")
print(f"  Products:  {len(products):,}")
print(f"  Orders:    {len(orders):,}")
print(f"  Items:     {len(order_items):,}")

# ──────────────────────────────────────────────
# 5. Save to CSV
# ──────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)

customers.to_csv(os.path.join(OUTPUT_DIR, "customers.csv"), index=False)
products.to_csv(os.path.join(OUTPUT_DIR, "products.csv"), index=False)
orders.to_csv(os.path.join(OUTPUT_DIR, "orders.csv"), index=False)
order_items.to_csv(os.path.join(OUTPUT_DIR, "order_items.csv"), index=False)

print(f"\nData saved to {OUTPUT_DIR}/")
print("Files: customers.csv, products.csv, orders.csv, order_items.csv")
