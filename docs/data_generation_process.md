# Data Generation Process & Ground Truth Documentation

## Overview

The `statistical-bi-platform` synthetic data generator (`core/generator/`) produces realistic, seeded, reproducible relational datasets for retail sales intelligence. To make statistical inference, hypothesis testing, regression models, and A/B test validations rigorous and meaningful, true ground-truth relationships are engineered into the data generation process.

---

## Data Schema & Entity Relationships

1. **Customers (`customers.parquet`)**: `customer_id`, `region`, `segment`, `income_bracket`, `age`, `signup_date`, `churn_risk_score`.
2. **Products (`products.parquet`)**: `product_id`, `category`, `sub_category`, `unit_price`, `cost_price`, `is_active`.
3. **Stores (`stores.parquet`)**: `store_id`, `region`, `store_type`, `sqft`, `monthly_rent`, `is_open`.
4. **Employees (`employees.parquet`)**: `employee_id`, `store_id`, `role`, `base_salary`, `tenure_years`.
5. **Holiday Calendar (`holidays.parquet`)**: `date`, `year`, `month`, `day`, `day_of_week`, `is_weekend`, `is_holiday`, `holiday_name`, `is_promo_event`, `promo_name`.
6. **Daily Weather (`weather.parquet`)**: `date`, `region`, `temperature_f`, `precipitation_inches`, `condition`.
7. **Orders (`orders.parquet`)**: `order_id`, `customer_id`, `store_id`, `order_date`, `channel`, `subtotal`, `tax`, `total_amount`, `total_cost`, `net_profit`, `is_promo_applied`.
8. **Order Items (`order_items.parquet`)**: `item_id`, `order_id`, `product_id`, `quantity`, `unit_price`, `discount_pct`, `line_subtotal`, `line_cost`, `line_margin`.
9. **Marketing Campaigns (`campaigns.parquet`)**: `campaign_id`, `campaign_name`, `channel`, `target_segment`, `budget`, `status`.
10. **Discounts (`discounts.parquet`)**: `discount_id`, `discount_code`, `discount_pct`, `eligible_category`, `is_active`.
11. **Returns (`returns.parquet`)**: `return_id`, `order_id`, `product_id`, `reason`, `refund_amount`, `is_restockable`.
12. **Inventory (`inventory.parquet`)**: `inventory_id`, `store_id`, `product_id`, `stock_on_hand`, `reorder_point`, `reorder_quantity`, `is_below_reorder`.

---

## Engineered Ground Truth Relationships (Statistical Signal)

### 1. Promotional Demand Lift (A/B & Hypothesis Testing Ground Truth)
- **Effect**: Orders placed during promotional events receive a 15% discount and experience a **+35% demand lift** in item quantity ($p < 0.001$).
- **Validation**: Hypothesis testing modules (e.g., independent two-sample t-test / Mann-Whitney U) should reject the null hypothesis of equal sales volume between promotional and non-promotional days with high statistical power.

### 2. Weather & Temperature Seasonality Effect
- **Effect**: Daily temperatures follow an annual sinusoidal wave $\text{Temp}(t) = \text{Base} + 25 \sin\left(\frac{2\pi (t-105)}{365.25}\right) + \epsilon$. When temperature exceeds $85^\circ\text{F}$, `Beverages` sales volume increases by **+40%**, while cold days ($<35^\circ\text{F}$) decrease volume by **-30%**.
- **Validation**: Regression modules (multiple linear regression / ANOVA) should detect strong positive temperature interaction coefficients for beverage sales.

### 3. Customer Segment Purchasing Power
- **Effect**: `Enterprise` and `Corporate` customer segments order using a Poisson distribution with $\lambda = 2.0$, compared to $\lambda = 1.2$ for `Consumer` segments, yielding $2.5\times$ higher order quantities and unit revenues.
- **Validation**: Segment-level ANOVA and Kruskal-Wallis non-parametric tests should confirm statistically significant differences across customer segments ($p < 0.001$).

### 4. Product Profit Margins
- **Effect**: Product cost prices are generated with uniform profit margins between **30% and 60%** relative to retail unit prices ($\text{Cost} = \text{Price} \times (1 - \text{Margin})$).
- **Validation**: Financial KPI modules must confirm margin distributions fall strictly within $[0.30, 0.60]$.

---

## Reproducibility & Seeding Guarantee

All distributions use `SeededRNG` built upon `numpy.random.default_rng(seed)`. Supplying the same integer seed guarantees 100% bit-for-bit identical tables, row counts, and numerical fields across platform runs.
