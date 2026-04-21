-- ============================================================
-- 01_revenue_analysis.sql
-- Monthly/quarterly revenue trends, YoY growth, moving averages
-- ============================================================

-- 1. Monthly Revenue Summary
-- Shows total revenue, order count, and AOV by month
SELECT
    strftime('%Y-%m', order_date) AS year_month,
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(DISTINCT customer_id) AS unique_customers,
    ROUND(SUM(total_amount), 2) AS gross_revenue,
    ROUND(SUM(CASE WHEN status = 'Returned' THEN total_amount ELSE 0 END), 2) AS returned_revenue,
    ROUND(SUM(CASE WHEN status = 'Cancelled' THEN total_amount ELSE 0 END), 2) AS cancelled_revenue,
    ROUND(SUM(CASE WHEN status = 'Delivered' THEN total_amount ELSE 0 END), 2) AS net_revenue,
    ROUND(AVG(total_amount), 2) AS avg_order_value,
    ROUND(SUM(discount), 2) AS total_discounts
FROM orders
WHERE status != 'Cancelled'
GROUP BY strftime('%Y-%m', order_date)
ORDER BY year_month;


-- 2. Year-over-Year Growth Rate
-- Compares each month against the same month in the prior year
WITH monthly AS (
    SELECT
        CAST(strftime('%Y', order_date) AS INTEGER) AS yr,
        CAST(strftime('%m', order_date) AS INTEGER) AS mo,
        ROUND(SUM(total_amount), 2) AS revenue
    FROM orders
    WHERE status = 'Delivered'
    GROUP BY yr, mo
)
SELECT
    curr.yr,
    curr.mo,
    curr.revenue AS current_revenue,
    prev.revenue AS prior_year_revenue,
    ROUND((curr.revenue - prev.revenue) / prev.revenue * 100, 2) AS yoy_growth_pct
FROM monthly curr
LEFT JOIN monthly prev
    ON curr.yr = prev.yr + 1
    AND curr.mo = prev.mo
WHERE prev.revenue IS NOT NULL
ORDER BY curr.yr, curr.mo;


-- 3. 3-Month Rolling Average Revenue
-- Smooths out short-term fluctuations to reveal underlying trend
WITH monthly_rev AS (
    SELECT
        strftime('%Y-%m', order_date) AS year_month,
        ROUND(SUM(total_amount), 2) AS revenue
    FROM orders
    WHERE status = 'Delivered'
    GROUP BY year_month
)
SELECT
    year_month,
    revenue,
    ROUND(AVG(revenue) OVER (
        ORDER BY year_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 2) AS rolling_3m_avg
FROM monthly_rev
ORDER BY year_month;


-- 4. Revenue by Payment Method
SELECT
    payment_method,
    COUNT(*) AS order_count,
    ROUND(SUM(total_amount), 2) AS total_revenue,
    ROUND(AVG(total_amount), 2) AS avg_order_value,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM orders WHERE status = 'Delivered'), 2) AS pct_of_orders
FROM orders
WHERE status = 'Delivered'
GROUP BY payment_method
ORDER BY total_revenue DESC;
