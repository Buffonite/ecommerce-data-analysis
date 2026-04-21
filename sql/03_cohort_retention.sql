-- ============================================================
-- 03_cohort_retention.sql
-- Monthly cohort retention analysis
-- ============================================================

-- 1. Define cohorts by first purchase month, then track retention
WITH first_purchase AS (
    SELECT
        customer_id,
        strftime('%Y-%m', MIN(order_date)) AS cohort_month
    FROM orders
    WHERE status = 'Delivered'
    GROUP BY customer_id
),
order_months AS (
    SELECT DISTINCT
        o.customer_id,
        fp.cohort_month,
        strftime('%Y-%m', o.order_date) AS order_month,
        -- Calculate months since cohort start
        (CAST(strftime('%Y', o.order_date) AS INTEGER) - CAST(substr(fp.cohort_month, 1, 4) AS INTEGER)) * 12
        + (CAST(strftime('%m', o.order_date) AS INTEGER) - CAST(substr(fp.cohort_month, 6, 2) AS INTEGER))
        AS months_since_first
    FROM orders o
    JOIN first_purchase fp ON o.customer_id = fp.customer_id
    WHERE o.status = 'Delivered'
),
cohort_size AS (
    SELECT cohort_month, COUNT(DISTINCT customer_id) AS n_customers
    FROM first_purchase
    GROUP BY cohort_month
)
SELECT
    om.cohort_month,
    cs.n_customers AS cohort_size,
    om.months_since_first AS period,
    COUNT(DISTINCT om.customer_id) AS retained_customers,
    ROUND(100.0 * COUNT(DISTINCT om.customer_id) / cs.n_customers, 2) AS retention_rate
FROM order_months om
JOIN cohort_size cs ON om.cohort_month = cs.cohort_month
WHERE om.months_since_first BETWEEN 0 AND 12
GROUP BY om.cohort_month, cs.n_customers, om.months_since_first
ORDER BY om.cohort_month, om.months_since_first;


-- 2. Cohort Revenue Over Time
WITH first_purchase AS (
    SELECT
        customer_id,
        strftime('%Y-%m', MIN(order_date)) AS cohort_month
    FROM orders
    WHERE status = 'Delivered'
    GROUP BY customer_id
)
SELECT
    fp.cohort_month,
    (CAST(strftime('%Y', o.order_date) AS INTEGER) - CAST(substr(fp.cohort_month, 1, 4) AS INTEGER)) * 12
    + (CAST(strftime('%m', o.order_date) AS INTEGER) - CAST(substr(fp.cohort_month, 6, 2) AS INTEGER))
    AS months_since_first,
    COUNT(DISTINCT o.customer_id) AS active_customers,
    ROUND(SUM(o.total_amount), 2) AS cohort_revenue,
    ROUND(AVG(o.total_amount), 2) AS avg_order_value
FROM orders o
JOIN first_purchase fp ON o.customer_id = fp.customer_id
WHERE o.status = 'Delivered'
GROUP BY fp.cohort_month, months_since_first
HAVING months_since_first BETWEEN 0 AND 12
ORDER BY fp.cohort_month, months_since_first;
