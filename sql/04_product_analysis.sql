-- ============================================================
-- 04_product_analysis.sql
-- Product & category performance, basket analysis
-- ============================================================

-- 1. Category Performance Dashboard
SELECT
    p.category,
    COUNT(DISTINCT oi.order_id) AS orders_with_category,
    SUM(oi.quantity) AS units_sold,
    ROUND(SUM(oi.line_total), 2) AS gross_revenue,
    ROUND(SUM(oi.line_total - (p.cost * oi.quantity)), 2) AS gross_profit,
    ROUND(100.0 * SUM(oi.line_total - (p.cost * oi.quantity)) / SUM(oi.line_total), 2) AS profit_margin_pct,
    ROUND(AVG(p.avg_rating), 2) AS avg_product_rating,
    ROUND(AVG(oi.unit_price), 2) AS avg_unit_price
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.status = 'Delivered'
GROUP BY p.category
ORDER BY gross_revenue DESC;


-- 2. Top 20 Products by Revenue
SELECT
    p.product_id,
    p.category,
    p.price,
    p.avg_rating,
    SUM(oi.quantity) AS total_units,
    ROUND(SUM(oi.line_total), 2) AS total_revenue,
    COUNT(DISTINCT oi.order_id) AS order_count,
    ROUND(SUM(oi.line_total - (p.cost * oi.quantity)), 2) AS gross_profit
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.status = 'Delivered'
GROUP BY p.product_id, p.category, p.price, p.avg_rating
ORDER BY total_revenue DESC
LIMIT 20;


-- 3. Average Basket Size & Composition
SELECT
    strftime('%Y-%m', o.order_date) AS year_month,
    ROUND(AVG(item_count), 2) AS avg_items_per_order,
    ROUND(AVG(o.total_amount), 2) AS avg_order_value,
    ROUND(AVG(unique_cats), 2) AS avg_categories_per_order
FROM orders o
JOIN (
    SELECT
        oi.order_id,
        SUM(oi.quantity) AS item_count,
        COUNT(DISTINCT p.category) AS unique_cats
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    GROUP BY oi.order_id
) basket ON o.order_id = basket.order_id
WHERE o.status = 'Delivered'
GROUP BY year_month
ORDER BY year_month;


-- 4. Return Rate by Category
SELECT
    p.category,
    COUNT(DISTINCT CASE WHEN o.status = 'Delivered' THEN o.order_id END) AS delivered_orders,
    COUNT(DISTINCT CASE WHEN o.status = 'Returned' THEN o.order_id END) AS returned_orders,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.status = 'Returned' THEN o.order_id END)
        / NULLIF(COUNT(DISTINCT o.order_id), 0), 2) AS return_rate_pct
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.status IN ('Delivered', 'Returned')
GROUP BY p.category
ORDER BY return_rate_pct DESC;
