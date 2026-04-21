"""
E-Commerce Analytics — Senior Data Analyst Portfolio Project
=============================================================
Comprehensive analysis of an online retail dataset covering 2022–2024.

Sections:
  1. Data Loading & Validation
  2. Exploratory Data Analysis (EDA)
  3. Revenue & Growth Trend Analysis
  4. Customer Segmentation (RFM)
  5. Cohort Retention Analysis
  6. Statistical Hypothesis Testing
  7. Churn Prediction Model
  8. Executive Summary Visualizations

Author: Data Analyst Portfolio Project
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from datetime import datetime
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.preprocessing import LabelEncoder
import sqlite3
import os

# ──────────────────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "data")
FIG_DIR = os.path.join(BASE, "..", "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = sns.color_palette("muted", 10)

def save_fig(name, fig=None, dpi=150):
    target = fig or plt
    target.savefig(os.path.join(FIG_DIR, name), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close("all")
    print(f"  ✓ Saved {name}")


# ══════════════════════════════════════════════════════════
# 1. DATA LOADING & VALIDATION
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("1. DATA LOADING & VALIDATION")
print("=" * 60)

customers = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"), parse_dates=["signup_date"])
products = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))
orders = pd.read_csv(os.path.join(DATA_DIR, "orders.csv"), parse_dates=["order_date", "delivery_date"])
order_items = pd.read_csv(os.path.join(DATA_DIR, "order_items.csv"))

# Quick validation
for name, df in [("customers", customers), ("products", products),
                  ("orders", orders), ("order_items", order_items)]:
    print(f"\n{name}: {df.shape[0]:,} rows × {df.shape[1]} cols")
    nulls = df.isnull().sum()
    if nulls.any():
        print(f"  Nulls: {nulls[nulls > 0].to_dict()}")

# Derived columns
orders["order_month"] = orders["order_date"].dt.to_period("M")
orders["order_year"] = orders["order_date"].dt.year
orders["order_quarter"] = orders["order_date"].dt.to_period("Q")

delivered = orders[orders["status"] == "Delivered"].copy()
print(f"\nDelivered orders: {len(delivered):,} / {len(orders):,} ({100*len(delivered)/len(orders):.1f}%)")


# ══════════════════════════════════════════════════════════
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 2a. Order Status Distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

status_counts = orders["status"].value_counts()
axes[0].pie(status_counts.values, labels=status_counts.index, autopct="%1.1f%%",
            colors=COLORS[:len(status_counts)], startangle=90)
axes[0].set_title("Order Status Distribution", fontsize=13, fontweight="bold")

# 2b. Orders by Region
region_orders = (orders.merge(customers[["customer_id", "region"]], on="customer_id")
                 .groupby("region")["order_id"].count().sort_values(ascending=True))
region_orders.plot.barh(ax=axes[1], color=COLORS[1])
axes[1].set_title("Orders by Region", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Number of Orders")

# 2c. Revenue Distribution
axes[2].hist(delivered["total_amount"], bins=60, color=COLORS[2], edgecolor="white", alpha=0.85)
axes[2].axvline(delivered["total_amount"].median(), color="red", linestyle="--", label=f'Median: ${delivered["total_amount"].median():.0f}')
axes[2].axvline(delivered["total_amount"].mean(), color="orange", linestyle="--", label=f'Mean: ${delivered["total_amount"].mean():.0f}')
axes[2].legend()
axes[2].set_title("Order Value Distribution", fontsize=13, fontweight="bold")
axes[2].set_xlabel("Order Total ($)")
axes[2].set_ylabel("Frequency")

plt.tight_layout()
save_fig("01_eda_overview.png")

# 2d. Category Revenue Breakdown
merged_items = order_items.merge(products[["product_id", "category", "cost"]], on="product_id")
merged_items = merged_items.merge(orders[["order_id", "status"]], on="order_id")
delivered_items = merged_items[merged_items["status"] == "Delivered"]

cat_revenue = (delivered_items.groupby("category")["line_total"]
               .sum().sort_values(ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

cat_revenue.plot.bar(ax=axes[0], color=COLORS[:len(cat_revenue)], edgecolor="white")
axes[0].set_title("Revenue by Product Category", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Revenue ($)")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))

# Profit margin by category
cat_profit = delivered_items.groupby("category").apply(
    lambda g: pd.Series({
        "revenue": g["line_total"].sum(),
        "profit": (g["line_total"] - g["cost"] * g["quantity"]).sum()
    })
)
cat_profit["margin_pct"] = (cat_profit["profit"] / cat_profit["revenue"] * 100).round(1)
cat_profit["margin_pct"].sort_values().plot.barh(ax=axes[1], color=COLORS[3])
axes[1].set_title("Profit Margin by Category (%)", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Profit Margin (%)")
for i, (idx, val) in enumerate(cat_profit["margin_pct"].sort_values().items()):
    axes[1].text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=10)

plt.tight_layout()
save_fig("02_category_performance.png")


# ══════════════════════════════════════════════════════════
# 3. REVENUE & GROWTH TREND ANALYSIS
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("3. REVENUE & GROWTH TRENDS")
print("=" * 60)

monthly = (delivered.groupby("order_month")
           .agg(revenue=("total_amount", "sum"),
                orders=("order_id", "count"),
                customers=("customer_id", "nunique"),
                aov=("total_amount", "mean"))
           .reset_index())
monthly["month_dt"] = monthly["order_month"].dt.to_timestamp()
monthly["rolling_3m"] = monthly["revenue"].rolling(3, min_periods=1).mean()

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 3a. Revenue Trend with Rolling Average
axes[0, 0].plot(monthly["month_dt"], monthly["revenue"], marker="o", markersize=4,
                color=COLORS[0], alpha=0.6, label="Monthly Revenue")
axes[0, 0].plot(monthly["month_dt"], monthly["rolling_3m"], linewidth=2.5,
                color=COLORS[3], label="3-Month Rolling Avg")
axes[0, 0].fill_between(monthly["month_dt"], monthly["revenue"], alpha=0.1, color=COLORS[0])
axes[0, 0].set_title("Monthly Revenue Trend", fontsize=13, fontweight="bold")
axes[0, 0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
axes[0, 0].legend()
axes[0, 0].tick_params(axis="x", rotation=45)

# 3b. Order Volume
axes[0, 1].bar(monthly["month_dt"], monthly["orders"], color=COLORS[1], alpha=0.8, width=25)
axes[0, 1].set_title("Monthly Order Volume", fontsize=13, fontweight="bold")
axes[0, 1].set_ylabel("Orders")
axes[0, 1].tick_params(axis="x", rotation=45)

# 3c. Average Order Value Trend
axes[1, 0].plot(monthly["month_dt"], monthly["aov"], marker="s", markersize=4,
                color=COLORS[2], linewidth=2)
axes[1, 0].axhline(monthly["aov"].mean(), color="gray", linestyle="--", alpha=0.5,
                    label=f'Overall Avg: ${monthly["aov"].mean():.2f}')
axes[1, 0].set_title("Average Order Value (AOV) Trend", fontsize=13, fontweight="bold")
axes[1, 0].set_ylabel("AOV ($)")
axes[1, 0].legend()
axes[1, 0].tick_params(axis="x", rotation=45)

# 3d. New vs Returning Customers
first_orders = delivered.groupby("customer_id")["order_date"].min().reset_index()
first_orders.columns = ["customer_id", "first_order_date"]
delivered_with_first = delivered.merge(first_orders, on="customer_id")
delivered_with_first["is_new"] = (
    delivered_with_first["order_date"].dt.to_period("M") ==
    delivered_with_first["first_order_date"].dt.to_period("M")
)

new_vs_ret = (delivered_with_first.groupby(["order_month", "is_new"])["customer_id"]
              .nunique().unstack(fill_value=0))
new_vs_ret.columns = ["Returning", "New"]
new_vs_ret.index = new_vs_ret.index.to_timestamp()

new_vs_ret.plot.bar(stacked=True, ax=axes[1, 1], color=[COLORS[4], COLORS[5]], width=0.8)
axes[1, 1].set_title("New vs. Returning Customers", fontsize=13, fontweight="bold")
axes[1, 1].set_ylabel("Unique Customers")
axes[1, 1].tick_params(axis="x", rotation=45)
axes[1, 1].legend(loc="upper left")

plt.tight_layout()
save_fig("03_revenue_trends.png")

# Print key metrics
total_rev = delivered["total_amount"].sum()
print(f"  Total Revenue (Delivered): ${total_rev:,.2f}")
print(f"  Average Order Value: ${delivered['total_amount'].mean():.2f}")
print(f"  Median Order Value: ${delivered['total_amount'].median():.2f}")


# ══════════════════════════════════════════════════════════
# 4. CUSTOMER SEGMENTATION — RFM ANALYSIS
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("4. RFM CUSTOMER SEGMENTATION")
print("=" * 60)

snapshot_date = delivered["order_date"].max() + pd.Timedelta(days=1)

rfm = (delivered.groupby("customer_id")
       .agg(recency=("order_date", lambda x: (snapshot_date - x.max()).days),
            frequency=("order_id", "nunique"),
            monetary=("total_amount", "sum"))
       .reset_index())

# Score 1-5 using quantiles
for col in ["recency", "frequency", "monetary"]:
    ascending = col == "recency"  # lower recency = better
    labels = [5,4,3,2,1] if ascending else [1,2,3,4,5]
    try:
        rfm[f"{col[0]}_score"] = pd.qcut(rfm[col], 5, labels=labels)
    except ValueError:
        rfm[f"{col[0]}_score"] = pd.qcut(rfm[col].rank(method="first"), 5, labels=labels)
    rfm[f"{col[0]}_score"] = rfm[f"{col[0]}_score"].astype(int)

rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

# Segment labels
def assign_segment(row):
    r, f = row["r_score"], row["f_score"]
    if r >= 4 and f >= 4:
        return "Champions"
    elif r >= 3 and f >= 3:
        return "Loyal Customers"
    elif r >= 4 and f <= 2:
        return "New Customers"
    elif r <= 2 and f >= 3:
        return "At Risk"
    elif r <= 2 and f <= 2:
        return "Lost"
    else:
        return "Potential Loyalists"

rfm["segment"] = rfm.apply(assign_segment, axis=1)

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# 4a. Segment Distribution
seg_counts = rfm["segment"].value_counts()
seg_order = ["Champions", "Loyal Customers", "Potential Loyalists", "New Customers", "At Risk", "Lost"]
seg_counts = seg_counts.reindex(seg_order).dropna()

seg_colors = {"Champions": "#2ecc71", "Loyal Customers": "#3498db",
              "Potential Loyalists": "#9b59b6", "New Customers": "#f39c12",
              "At Risk": "#e67e22", "Lost": "#e74c3c"}
bar_colors = [seg_colors.get(s, "gray") for s in seg_counts.index]

seg_counts.plot.bar(ax=axes[0], color=bar_colors, edgecolor="white")
axes[0].set_title("Customer Segments (RFM)", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Number of Customers")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right")
for i, v in enumerate(seg_counts.values):
    axes[0].text(i, v + 20, str(v), ha="center", fontsize=10, fontweight="bold")

# 4b. Avg Monetary by Segment
seg_monetary = rfm.groupby("segment")["monetary"].mean().reindex(seg_order).dropna()
seg_monetary.plot.barh(ax=axes[1], color=[seg_colors.get(s, "gray") for s in seg_monetary.index])
axes[1].set_title("Avg Lifetime Value by Segment", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Average Monetary Value ($)")

# 4c. RFM Scatter — Frequency vs Monetary colored by Recency
scatter = axes[2].scatter(rfm["frequency"], rfm["monetary"], c=rfm["recency"],
                          cmap="RdYlGn_r", alpha=0.5, s=15, edgecolors="none")
plt.colorbar(scatter, ax=axes[2], label="Recency (days)")
axes[2].set_title("Frequency vs. Monetary (colored by Recency)", fontsize=13, fontweight="bold")
axes[2].set_xlabel("Purchase Frequency")
axes[2].set_ylabel("Total Spend ($)")

plt.tight_layout()
save_fig("04_rfm_segmentation.png")

print("\nRFM Segment Summary:")
print(rfm.groupby("segment").agg(
    customers=("customer_id", "count"),
    avg_recency=("recency", "mean"),
    avg_frequency=("frequency", "mean"),
    avg_monetary=("monetary", "mean")
).round(1).to_string())


# ══════════════════════════════════════════════════════════
# 5. COHORT RETENTION ANALYSIS
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("5. COHORT RETENTION ANALYSIS")
print("=" * 60)

# Assign cohort
delivered_cohort = delivered.copy()
first_month = delivered_cohort.groupby("customer_id")["order_month"].min().reset_index()
first_month.columns = ["customer_id", "cohort"]
delivered_cohort = delivered_cohort.merge(first_month, on="customer_id")
delivered_cohort["periods"] = (delivered_cohort["order_month"] - delivered_cohort["cohort"]).apply(lambda x: x.n)

# Cohort table
cohort_data = (delivered_cohort.groupby(["cohort", "periods"])["customer_id"]
               .nunique().reset_index())
cohort_data.columns = ["cohort", "period", "customers"]

cohort_size = cohort_data[cohort_data["period"] == 0][["cohort", "customers"]].rename(
    columns={"customers": "cohort_size"})
cohort_data = cohort_data.merge(cohort_size, on="cohort")
cohort_data["retention"] = (cohort_data["customers"] / cohort_data["cohort_size"] * 100).round(2)

# Pivot for heatmap — limit to first 12 months and cohorts with enough data
cohort_pivot = cohort_data.pivot(index="cohort", columns="period", values="retention")
# Keep only quarterly cohorts for readability
quarterly_cohorts = [c for c in cohort_pivot.index if c.month in [1, 4, 7, 10]]
cohort_pivot_q = cohort_pivot.loc[cohort_pivot.index.isin(quarterly_cohorts)]
cohort_pivot_q = cohort_pivot_q.iloc[:, :13]  # first 12 periods

fig, ax = plt.subplots(figsize=(16, 8))
sns.heatmap(cohort_pivot_q, annot=True, fmt=".0f", cmap="YlOrRd_r",
            linewidths=0.5, ax=ax, vmin=0, vmax=100,
            cbar_kws={"label": "Retention Rate (%)"})
ax.set_title("Monthly Cohort Retention Heatmap (Quarterly Cohorts)", fontsize=14, fontweight="bold")
ax.set_xlabel("Months Since First Purchase")
ax.set_ylabel("Cohort (First Purchase Month)")
ax.set_yticklabels([str(c) for c in cohort_pivot_q.index], rotation=0)

save_fig("05_cohort_retention.png")

avg_retention = cohort_data.groupby("period")["retention"].mean()
print(f"\n  Month-1 Avg Retention: {avg_retention.get(1, 0):.1f}%")
print(f"  Month-6 Avg Retention: {avg_retention.get(6, 0):.1f}%")
print(f"  Month-12 Avg Retention: {avg_retention.get(12, 0):.1f}%")


# ══════════════════════════════════════════════════════════
# 6. STATISTICAL HYPOTHESIS TESTING
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("6. STATISTICAL HYPOTHESIS TESTING")
print("=" * 60)

# Test 1: Do VIP customers have significantly higher AOV than Regular customers?
vip_aov = delivered.merge(customers[["customer_id", "customer_segment"]], on="customer_id")
vip_orders = vip_aov[vip_aov["customer_segment"] == "VIP"]["total_amount"]
regular_orders = vip_aov[vip_aov["customer_segment"] == "Regular"]["total_amount"]

t_stat, p_val = stats.ttest_ind(vip_orders, regular_orders, equal_var=False)
print(f"\n  Test 1: VIP vs Regular AOV (Welch's t-test)")
print(f"    VIP Mean AOV: ${vip_orders.mean():.2f}")
print(f"    Regular Mean AOV: ${regular_orders.mean():.2f}")
print(f"    t-statistic: {t_stat:.4f}, p-value: {p_val:.6f}")
print(f"    Result: {'Significant' if p_val < 0.05 else 'Not Significant'} at α=0.05")

# Test 2: Chi-squared — Is payment method preference independent of region?
payment_region = (delivered.merge(customers[["customer_id", "region"]], on="customer_id")
                  .groupby(["region", "payment_method"]).size().unstack(fill_value=0))
chi2, p_chi, dof, expected = stats.chi2_contingency(payment_region)
print(f"\n  Test 2: Payment Method vs Region (Chi-squared)")
print(f"    χ² = {chi2:.2f}, p-value = {p_chi:.6f}, dof = {dof}")
print(f"    Result: {'Dependent' if p_chi < 0.05 else 'Independent'} at α=0.05")

# Test 3: ANOVA — Does AOV differ across acquisition channels?
channel_aov = delivered.merge(customers[["customer_id", "acquisition_channel"]], on="customer_id")
groups = [g["total_amount"].values for _, g in channel_aov.groupby("acquisition_channel")]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"\n  Test 3: AOV across Acquisition Channels (ANOVA)")
print(f"    F-statistic: {f_stat:.4f}, p-value: {p_anova:.6f}")
print(f"    Result: {'Significant difference' if p_anova < 0.05 else 'No significant difference'} at α=0.05")

# Visualization of statistical tests
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Box plot: VIP vs Regular
axes[0].boxplot([vip_orders.values, regular_orders.values],
                labels=["VIP", "Regular"], patch_artist=True,
                boxprops=dict(facecolor=COLORS[0], alpha=0.7),
                medianprops=dict(color="red", linewidth=2))
axes[0].set_title(f"VIP vs Regular AOV\n(p={p_val:.4f})", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Order Value ($)")

# Heatmap: Payment × Region
sns.heatmap(payment_region.div(payment_region.sum(axis=1), axis=0) * 100,
            annot=True, fmt=".1f", cmap="Blues", ax=axes[1],
            cbar_kws={"label": "% within Region"})
axes[1].set_title(f"Payment Method by Region (%)\n(χ²={chi2:.1f}, p={p_chi:.4f})",
                  fontsize=12, fontweight="bold")

# Bar plot: AOV by channel
channel_means = channel_aov.groupby("acquisition_channel")["total_amount"].mean().sort_values()
channel_means.plot.barh(ax=axes[2], color=COLORS[2])
axes[2].set_title(f"AOV by Acquisition Channel\n(ANOVA p={p_anova:.4f})", fontsize=12, fontweight="bold")
axes[2].set_xlabel("Average Order Value ($)")

plt.tight_layout()
save_fig("06_statistical_tests.png")


# ══════════════════════════════════════════════════════════
# 7. CHURN PREDICTION MODEL
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("7. CHURN PREDICTION MODEL")
print("=" * 60)

# Define churn using a holdout approach:
# Use orders up to 2024-06-30 as "observation period" to build features,
# then label churn based on whether the customer ordered in Jul-Dec 2024.
obs_cutoff = pd.Timestamp("2024-06-30")
obs_delivered = delivered[delivered["order_date"] <= obs_cutoff]
future_delivered = delivered[delivered["order_date"] > obs_cutoff]

obs_snapshot = obs_cutoff + pd.Timedelta(days=1)

cust_features = obs_delivered.groupby("customer_id").agg(
    recency=("order_date", lambda x: (obs_snapshot - x.max()).days),
    frequency=("order_id", "nunique"),
    monetary=("total_amount", "sum"),
    avg_order_value=("total_amount", "mean"),
    order_span_days=("order_date", lambda x: (x.max() - x.min()).days),
    avg_days_between_orders=("order_date", lambda x: x.sort_values().diff().dt.days.mean() if len(x) > 1 else np.nan),
).reset_index()

# Fill NaN for single-order customers
cust_features["avg_days_between_orders"] = cust_features["avg_days_between_orders"].fillna(999)

# Merge customer attributes
cust_features = cust_features.merge(
    customers[["customer_id", "region", "acquisition_channel", "customer_segment", "age", "gender"]],
    on="customer_id"
)

# Label: churned if NO orders after observation period
future_buyers = set(future_delivered["customer_id"].unique())
cust_features["churned"] = (~cust_features["customer_id"].isin(future_buyers)).astype(int)
print(f"  Churn rate: {cust_features['churned'].mean():.1%}")
print(f"  Churned: {cust_features['churned'].sum():,} / {len(cust_features):,}")

# Encode categoricals
le_dict = {}
for col in ["region", "acquisition_channel", "customer_segment", "gender"]:
    le = LabelEncoder()
    cust_features[col + "_enc"] = le.fit_transform(cust_features[col])
    le_dict[col] = le

feature_cols = ["recency", "frequency", "monetary", "avg_order_value",
                "order_span_days", "avg_days_between_orders", "age",
                "region_enc", "acquisition_channel_enc", "customer_segment_enc", "gender_enc"]

X = cust_features[feature_cols]
y = cust_features["churned"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

model = GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    min_samples_split=20, random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)

print(f"\n  Model: Gradient Boosting Classifier")
print(f"  ROC AUC: {auc:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Active", "Churned"]))

# Visualizations
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# 7a. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[0].plot(fpr, tpr, linewidth=2.5, color=COLORS[0], label=f"AUC = {auc:.3f}")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].fill_between(fpr, tpr, alpha=0.1, color=COLORS[0])
axes[0].set_title("ROC Curve — Churn Prediction", fontsize=13, fontweight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=12)

# 7b. Feature Importance
feat_imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
feat_imp.plot.barh(ax=axes[1], color=COLORS[2])
axes[1].set_title("Feature Importance", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Importance")

# 7c. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Active", "Churned"])
disp.plot(ax=axes[2], cmap="Blues", colorbar=False)
axes[2].set_title("Confusion Matrix", fontsize=13, fontweight="bold")

plt.tight_layout()
save_fig("07_churn_model.png")


# ══════════════════════════════════════════════════════════
# 8. EXECUTIVE KPI DASHBOARD
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("8. EXECUTIVE KPI DASHBOARD")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.suptitle("E-Commerce Performance Dashboard (2022–2024)", fontsize=18, fontweight="bold", y=1.02)

# KPI 1: Revenue by Quarter
quarterly = delivered.groupby("order_quarter")["total_amount"].sum().reset_index()
quarterly["qdt"] = quarterly["order_quarter"].dt.to_timestamp()
axes[0, 0].bar(range(len(quarterly)), quarterly["total_amount"], color=COLORS[0], alpha=0.85)
axes[0, 0].set_title("Quarterly Revenue", fontsize=13, fontweight="bold")
axes[0, 0].set_xticks(range(0, len(quarterly), 2))
axes[0, 0].set_xticklabels([str(q) for q in quarterly["order_quarter"].iloc[::2]], rotation=45, ha="right")
axes[0, 0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))

# KPI 2: Customer Acquisition Funnel
channel_cust = customers["acquisition_channel"].value_counts()
axes[0, 1].barh(channel_cust.index, channel_cust.values, color=COLORS[1])
axes[0, 1].set_title("Customer Acquisition by Channel", fontsize=13, fontweight="bold")
axes[0, 1].set_xlabel("Customers Acquired")

# KPI 3: Delivery Time Distribution
delivery_days = (delivered["delivery_date"] - delivered["order_date"]).dt.days.dropna()
axes[0, 2].hist(delivery_days, bins=range(0, 20), color=COLORS[2], edgecolor="white", alpha=0.85)
axes[0, 2].axvline(delivery_days.median(), color="red", linestyle="--", label=f"Median: {delivery_days.median():.0f} days")
axes[0, 2].set_title("Delivery Time Distribution", fontsize=13, fontweight="bold")
axes[0, 2].set_xlabel("Days to Deliver")
axes[0, 2].legend()

# KPI 4: Revenue by Day of Week
delivered["dow"] = delivered["order_date"].dt.day_name()
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_rev = delivered.groupby("dow")["total_amount"].mean().reindex(dow_order)
axes[1, 0].bar(dow_order, dow_rev, color=COLORS[4], alpha=0.85)
axes[1, 0].set_title("Avg. Revenue by Day of Week", fontsize=13, fontweight="bold")
axes[1, 0].set_ylabel("Avg. Order Value ($)")
axes[1, 0].tick_params(axis="x", rotation=45)

# KPI 5: Customer Segment Revenue Contribution
seg_rev = (delivered.merge(customers[["customer_id", "customer_segment"]], on="customer_id")
           .groupby("customer_segment")["total_amount"].sum())
axes[1, 1].pie(seg_rev, labels=seg_rev.index, autopct="%1.1f%%",
               colors=[seg_colors.get("Champions", COLORS[0]),
                       seg_colors.get("Loyal Customers", COLORS[1]),
                       seg_colors.get("At Risk", COLORS[2])],
               startangle=90, textprops={"fontsize": 11})
axes[1, 1].set_title("Revenue by Customer Segment", fontsize=13, fontweight="bold")

# KPI 6: Monthly Returning Customer Rate
returning_rate = new_vs_ret.copy()
returning_rate["returning_pct"] = returning_rate["Returning"] / (returning_rate["Returning"] + returning_rate["New"]) * 100
axes[1, 2].plot(returning_rate.index, returning_rate["returning_pct"],
                marker="o", markersize=4, linewidth=2, color=COLORS[5])
axes[1, 2].fill_between(returning_rate.index, returning_rate["returning_pct"], alpha=0.1, color=COLORS[5])
axes[1, 2].set_title("Returning Customer Rate (%)", fontsize=13, fontweight="bold")
axes[1, 2].set_ylabel("% Returning")
axes[1, 2].tick_params(axis="x", rotation=45)
axes[1, 2].set_ylim(0, 100)

plt.tight_layout()
save_fig("08_executive_dashboard.png")


# ══════════════════════════════════════════════════════════
# 9. SAVE SQL-READY DATABASE
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("9. EXPORTING TO SQLITE FOR SQL QUERIES")
print("=" * 60)

db_path = os.path.join(DATA_DIR, "ecommerce.db")
conn = sqlite3.connect(db_path)

customers.to_sql("customers", conn, if_exists="replace", index=False)
products.to_sql("products", conn, if_exists="replace", index=False)
orders[["order_id", "customer_id", "order_date", "delivery_date",
        "status", "subtotal", "discount", "shipping_cost",
        "total_amount", "payment_method"]].to_sql("orders", conn, if_exists="replace", index=False)
order_items.to_sql("order_items", conn, if_exists="replace", index=False)

conn.close()
print(f"  SQLite database saved: {db_path}")


print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
print(f"All figures saved to: {FIG_DIR}/")
