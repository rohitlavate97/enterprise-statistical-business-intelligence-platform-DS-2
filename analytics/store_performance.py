"""Store Performance & Efficiency Analyzer (Revenue per SqFt, Profit per Employee, Rent-to-Revenue)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


@dataclass
class StorePerformanceMetric:
    """Dataclass encapsulating store efficiency metrics."""

    store_id: str
    region: str
    store_type: str
    sqft: int
    monthly_rent: float
    total_revenue: float
    total_profit: float
    employee_count: int
    revenue_per_sqft: float
    profit_per_employee: float
    rent_to_revenue_pct: float


class StorePerformanceAnalyzer:
    """Multi-metric store performance and operational efficiency analyzer."""

    def analyze_store_efficiency(
        self,
        stores_df: pl.DataFrame | pl.LazyFrame,
        orders_df: pl.DataFrame | pl.LazyFrame,
        employees_df: pl.DataFrame | pl.LazyFrame,
    ) -> list[StorePerformanceMetric]:
        """Compute Revenue/SqFt, Profit/Employee, and Rent-to-Revenue ratios for every store."""
        stores = stores_df.collect() if isinstance(stores_df, pl.LazyFrame) else stores_df
        orders = orders_df.collect() if isinstance(orders_df, pl.LazyFrame) else orders_df
        employees = employees_df.collect() if isinstance(employees_df, pl.LazyFrame) else employees_df

        # Aggregate orders per store
        store_sales = orders.group_by("store_id").agg(
            [
                pl.col("total_amount").sum().alias("total_revenue"),
                pl.col("net_profit").sum().alias("total_profit"),
            ]
        )

        # Aggregate employee counts per store
        emp_counts = employees.group_by("store_id").agg(pl.col("employee_id").count().alias("emp_count"))

        # Join metadata
        merged = (
            stores.join(store_sales, on="store_id", how="left")
            .join(emp_counts, on="store_id", how="left")
            .fill_null(0)
        )

        results = []
        for row in merged.to_dicts():
            s_id = row["store_id"]
            sqft = row["sqft"]
            rent = float(row["monthly_rent"])
            rev = float(row["total_revenue"])
            profit = float(row["total_profit"])
            emp_cnt = max(1, int(row["emp_count"]))

            rev_sqft = (rev / sqft) if sqft > 0 else 0.0
            profit_emp = profit / emp_cnt
            annual_rent = rent * 12.0
            rent_rev_pct = (annual_rent / rev * 100.0) if rev > 0 else 0.0

            results.append(
                StorePerformanceMetric(
                    store_id=s_id,
                    region=row["region"],
                    store_type=row["store_type"],
                    sqft=sqft,
                    monthly_rent=rent,
                    total_revenue=float(np.round(rev, 2)),
                    total_profit=float(np.round(profit, 2)),
                    employee_count=emp_cnt,
                    revenue_per_sqft=float(np.round(rev_sqft, 2)),
                    profit_per_employee=float(np.round(profit_emp, 2)),
                    rent_to_revenue_pct=float(np.round(rent_rev_pct, 2)),
                )
            )

        results.sort(key=lambda x: x.revenue_per_sqft, reverse=True)
        return results
