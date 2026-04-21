# E-Commerce Analytics: Customer Behavior & Revenue Optimization

A comprehensive data analysis project demonstrating end-to-end analytical capabilities on an e-commerce dataset spanning **2022–2024**, covering **5,000 customers**, **23K+ orders**, and **$9.8M in revenue**.

This project showcases skills in **Python**, **SQL**, **statistical testing**, **predictive modeling**, and **business storytelling** — the core toolkit of a senior data analyst.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Key Findings](#key-findings)
- [Analysis Deep Dive](#analysis-deep-dive)
  - [1. Exploratory Data Analysis](#1-exploratory-data-analysis)
  - [2. Revenue & Growth Trends](#2-revenue--growth-trends)
  - [3. Customer Segmentation (RFM)](#3-customer-segmentation-rfm)
  - [4. Cohort Retention Analysis](#4-cohort-retention-analysis)
  - [5. Statistical Hypothesis Testing](#5-statistical-hypothesis-testing)
  - [6. Churn Prediction Model](#6-churn-prediction-model)
  - [7. Executive Dashboard](#7-executive-dashboard)
- [SQL Analysis](#sql-analysis)
- [Business Recommendations](#business-recommendations)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)

---

## Project Overview

**Objective:** Analyze customer purchasing behavior, identify revenue drivers, segment customers for targeted marketing, and build a predictive churn model to reduce customer attrition.

**Business Questions Answered:**

1. What are the revenue trends and growth patterns over 3 years?
2. Which customer segments drive the most value — and which are at risk?
3. How well does the business retain customers over time?
4. Can we predict which customers will churn in the next 6 months?
5. Are there statistically significant differences across customer segments?

---

## Dataset

| Table | Rows | Description |
|-------|------|-------------|
| `customers` | 5,000 | Demographics, acquisition channel, signup date |
| `orders` | 23,331 | Order details, status, payment, shipping |
| `order_items` | 49,067 | Line-item product details per order |
| `products` | 200 | Product catalog with cost and ratings |

Data covers **January 2022 – December 2024** across 5 global regions and 7 product categories.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| **Python** (Pandas, NumPy) | Data wrangling & analysis |
| **Matplotlib / Seaborn** | Data visualization |
| **SciPy** | Statistical hypothesis testing |
| **Scikit-learn** | Machine learning (churn prediction) |
| **SQL (SQLite)** | Database queries & business logic |
| **Git** | Version control |

---

## Key Findings

| Metric | Value |
|--------|-------|
| Total Revenue (Delivered) | **$9.8M** |
| Average Order Value | **$629.51** |
| Delivery Rate | **66.7%** |
| Month-1 Retention | **18.4%** |
| Month-12 Retention | **13.5%** |
| Churn Rate (6-month window) | **42.4%** |
| Churn Model AUC | **0.675** |

---

## Analysis Deep Dive

### 1. Exploratory Data Analysis

Initial exploration reveals order status distribution, regional order volume, and the right-skewed distribution of order values.

![EDA Overview](outputs/figures/01_eda_overview.png)

**Category Performance:** Electronics and Clothing dominate revenue. Profit margins vary significantly across categories, with Books showing the highest margin and Electronics the lowest — a classic volume-vs-margin tradeoff.

![Category Performance](outputs/figures/02_category_performance.png)

---

### 2. Revenue & Growth Trends

Monthly revenue shows strong upward growth with the 3-month rolling average smoothing seasonal noise. The new-vs-returning customer chart reveals the natural evolution of the customer base as the business matures.

![Revenue Trends](outputs/figures/03_revenue_trends.png)

**Key observations:**
- Revenue grew consistently as the customer base expanded from 2022 to 2024.
- Average Order Value (AOV) stabilized around $630 after initial volatility.
- The proportion of returning customers increases over time, indicating improving retention.

---

### 3. Customer Segmentation (RFM)

RFM (Recency, Frequency, Monetary) analysis segments customers into six actionable groups. Each customer is scored 1–5 on recency, frequency, and monetary value.

![RFM Segmentation](outputs/figures/04_rfm_segmentation.png)

| Segment | Count | Avg Recency (days) | Avg Frequency | Avg LTV |
|---------|-------|--------------------|--------------:|--------:|
| Champions | 981 | 23 | 6.1 | $3,793 |
| Loyal Customers | 943 | 66 | 4.0 | $2,515 |
| At Risk | 786 | 263 | 4.0 | $2,559 |
| Lost | 1,018 | 372 | 1.4 | $894 |
| New Customers | 487 | 27 | 1.6 | $1,020 |
| Potential Loyalists | 302 | 94 | 1.5 | $964 |

**Insight:** The "At Risk" segment (786 customers) has high historical spend ($2,559 avg) but hasn't purchased in ~9 months. This is the highest-ROI group for a re-engagement campaign.

---

### 4. Cohort Retention Analysis

Monthly cohorts are tracked over 12 months to measure repeat purchase behavior. The heatmap shows retention rates for quarterly cohorts.

![Cohort Retention](outputs/figures/05_cohort_retention.png)

**Key takeaway:** Average Month-1 retention is 18.4%, dropping to 13.5% by Month-12. The steepest drop occurs between Month 0 and Month 1, highlighting the critical importance of the post-first-purchase experience.

---

### 5. Statistical Hypothesis Testing

Three formal statistical tests were conducted to validate common business assumptions:

![Statistical Tests](outputs/figures/06_statistical_tests.png)

| Test | Hypothesis | Method | p-value | Result |
|------|-----------|--------|---------|--------|
| VIP vs Regular AOV | VIP customers spend more per order | Welch's t-test | 0.076 | **Not significant** (α=0.05) |
| Payment × Region | Payment preference depends on region | Chi-squared | 0.077 | **Independent** |
| AOV by Channel | AOV differs by acquisition channel | ANOVA | 0.853 | **No difference** |

**Insight:** Interestingly, VIP customers don't spend significantly more per order — they drive value through *frequency*, not order size. This has direct implications for loyalty program design: reward repeat purchases, not large baskets.

---

### 6. Churn Prediction Model

A Gradient Boosting Classifier predicts whether a customer will churn (no purchase in the following 6 months) using a temporal train/test split.

![Churn Model](outputs/figures/07_churn_model.png)

**Model Performance:**
- **ROC AUC: 0.675** — moderate predictive power, realistic for behavioral data
- Top predictive features: `recency`, `customer_segment`, `avg_order_value`, `monetary`

**Approach:** Features are computed from the observation period (Jan 2022 – Jun 2024), and the label is based on purchasing activity in Jul–Dec 2024. This temporal split prevents data leakage and simulates real deployment conditions.

---

### 7. Executive Dashboard

A unified KPI dashboard combining quarterly revenue, acquisition channels, delivery performance, day-of-week patterns, segment revenue contribution, and returning customer trends.

![Executive Dashboard](outputs/figures/08_executive_dashboard.png)

---

## SQL Analysis

The `sql/` directory contains production-ready SQL queries demonstrating complex analytical logic:

| File | Description |
|------|-------------|
| `01_revenue_analysis.sql` | Monthly revenue, YoY growth, rolling averages, payment method breakdown |
| `02_customer_segmentation.sql` | RFM scoring in SQL, customer lifetime value, segment performance |
| `03_cohort_retention.sql` | Monthly cohort retention rates, cohort revenue tracking |
| `04_product_analysis.sql` | Category performance, top products, basket analysis, return rates |

All queries are written for **SQLite** and can be executed against the included `data/ecommerce.db` database:

```bash
sqlite3 data/ecommerce.db < sql/01_revenue_analysis.sql
```

---

## Business Recommendations

Based on the analysis, the following actions are recommended:

1. **Re-engage "At Risk" customers** — 786 customers with $2,559 avg LTV haven't purchased in 9+ months. A targeted email campaign with a 10% discount could recover significant revenue.

2. **Optimize first-purchase experience** — Retention drops sharply after Month 0. Implement a post-purchase onboarding flow (thank-you email, product recommendations, loyalty invite) within the first 30 days.

3. **Redesign VIP loyalty program** — VIP customers drive value through frequency, not order size. Shift loyalty rewards from spend thresholds to purchase milestones.

4. **Investigate category margins** — Electronics drives the most revenue but has lower margins. Consider private-label alternatives or supplier renegotiation. Books offer the best margin — explore cross-sell opportunities.

5. **Deploy churn prediction model** — Integrate the GBM model into the CRM pipeline to flag at-risk customers 30 days before predicted churn, triggering automated retention campaigns.

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/ecommerce-analytics.git
cd ecommerce-analytics

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset
python src/generate_data.py

# 4. Run the full analysis (generates all figures + SQLite DB)
python src/analysis.py

# 5. (Optional) Run SQL queries
sqlite3 data/ecommerce.db < sql/01_revenue_analysis.sql
```

---

## Project Structure

```
ecommerce-analytics/
├── README.md
├── requirements.txt
├── data/
│   ├── customers.csv
│   ├── orders.csv
│   ├── order_items.csv
│   ├── products.csv
│   └── ecommerce.db          # SQLite database
├── sql/
│   ├── 01_revenue_analysis.sql
│   ├── 02_customer_segmentation.sql
│   ├── 03_cohort_retention.sql
│   └── 04_product_analysis.sql
├── src/
│   ├── generate_data.py       # Data generation script
│   └── analysis.py            # Main analysis pipeline
└── outputs/
    └── figures/
        ├── 01_eda_overview.png
        ├── 02_category_performance.png
        ├── 03_revenue_trends.png
        ├── 04_rfm_segmentation.png
        ├── 05_cohort_retention.png
        ├── 06_statistical_tests.png
        ├── 07_churn_model.png
        └── 08_executive_dashboard.png
```

---

## License

This project is open-source and available under the [MIT License](LICENSE).
