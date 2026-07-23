"""Core Business Intelligence KPIs module (Revenue, Profit, Margins, AOV, CLV, Retention, Repeat Rate)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


@dataclass
class KPIRecord:
    """Dataclass encapsulating calculated KPI metric formula, value, and assumption notes."""

    metric_name: str
    value: float
    unit: str
    formula: str
    sample_size: int
    caveat_note: str


class BusinessKPICalculator:
    """Enterprise Business Analytics KPI Engine implemented using Polars expressions."""

    def calculate_revenue_metrics(self, orders_df: pl.DataFrame | pl.LazyFrame) -> dict[str, KPIRecord]:
        """Compute Revenue, Profit, Margin %, and Average Order Value (AOV)."""
        df = orders_df.collect() if isinstance(orders_df, pl.LazyFrame) else orders_df
        n_orders = df.height

        if n_orders == 0:
            raise ValueError("Orders dataset cannot be empty.")

        total_rev = float(df["total_amount"].sum())
        total_cost = float(df["total_cost"].sum())
        total_profit = float(df["net_profit"].sum())

        margin_pct = (total_profit / total_rev * 100.0) if total_rev > 0 else 0.0
        aov = total_rev / n_orders

        return {
            "total_revenue": KPIRecord(
                metric_name="Total Revenue",
                value=total_rev,
                unit="USD",
                formula="Sum(order_total)",
                sample_size=n_orders,
                caveat_note="Includes sales tax and discounts.",
            ),
            "net_profit": KPIRecord(
                metric_name="Net Profit",
                value=total_profit,
                unit="USD",
                formula="Sum(subtotal - total_cost)",
                sample_size=n_orders,
                caveat_note="Calculated as subtotal revenue minus product cost.",
            ),
            "profit_margin_pct": KPIRecord(
                metric_name="Profit Margin %",
                value=float(np.round(margin_pct, 2)),
                unit="%",
                formula="(Net Profit / Total Revenue) * 100",
                sample_size=n_orders,
                caveat_note="Assumes linear cost allocation across categories.",
            ),
            "average_order_value": KPIRecord(
                metric_name="Average Order Value (AOV)",
                value=float(np.round(aov, 2)),
                unit="USD",
                formula="Total Revenue / Total Orders",
                sample_size=n_orders,
                caveat_note="Sensitive to outlier enterprise orders.",
            ),
        }

    def calculate_customer_metrics(self, orders_df: pl.DataFrame | pl.LazyFrame) -> dict[str, KPIRecord]:
        """Compute Repeat Customer Rate and Customer Lifetime Value (CLV)."""
        df = orders_df.collect() if isinstance(orders_df, pl.LazyFrame) else orders_df

        cust_summary = df.group_by("customer_id").agg(
            [
                pl.col("order_id").count().alias("order_count"),
                pl.col("total_amount").sum().alias("customer_spend"),
            ]
        )

        n_unique_cust = cust_summary.height
        if n_unique_cust == 0:
            raise ValueError("Customer orders cannot be empty.")

        repeat_cust = cust_summary.filter(pl.col("order_count") > 1).height
        repeat_rate = (repeat_cust / n_unique_cust * 100.0)

        avg_clv = float(cust_summary["customer_spend"].mean())

        return {
            "repeat_customer_rate": KPIRecord(
                metric_name="Repeat Customer Rate",
                value=float(np.round(repeat_rate, 2)),
                unit="%",
                formula="(Customers with >1 order / Total Unique Customers) * 100",
                sample_size=n_unique_cust,
                caveat_note="Does not account for observation window censorship.",
            ),
            "historical_clv": KPIRecord(
                metric_name="Historical Customer Lifetime Value (CLV)",
                value=float(np.round(avg_clv, 2)),
                unit="USD",
                formula="Sum(Customer Spend) / Total Unique Customers",
                sample_size=n_unique_cust,
                caveat_note="Reflects observed historical revenue, not forward predictive retention model.",
            ),
        }
