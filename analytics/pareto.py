"""ABC / Pareto Revenue Analysis Engine implementing 80/15/5 cumulative distribution."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


@dataclass
class ABCCategorySummary:
    """Dataclass encapsulating ABC Pareto category metrics."""

    category_class: str  # "Class A", "Class B", "Class C"
    product_count: int
    product_pct: float
    total_revenue: float
    revenue_pct: float


class ParetoAnalysisEngine:
    """ABC Product and Inventory Pareto Cumulative Revenue Classifier."""

    def compute_abc_classification(
        self, order_items_df: pl.DataFrame | pl.LazyFrame
    ) -> tuple[pl.DataFrame, list[ABCCategorySummary]]:
        """Classify products into A (80% rev), B (15% rev), C (5% rev) based on cumulative revenue."""
        items = order_items_df.collect() if isinstance(order_items_df, pl.LazyFrame) else order_items_df

        prod_rev = (
            items.group_by("product_id")
            .agg(pl.col("line_subtotal").sum().alias("total_revenue"))
            .sort("total_revenue", descending=True)
        )

        total_sum = float(prod_rev["total_revenue"].sum())
        n_prods = prod_rev.height

        if total_sum == 0 or n_prods == 0:
            raise ValueError("Order items dataset cannot be empty.")

        # Compute cumulative revenue percentage
        prod_abc = prod_rev.with_columns(
            (pl.col("total_revenue").cum_sum() / total_sum * 100.0).alias("cum_revenue_pct")
        ).with_columns(
            pl.when(pl.col("cum_revenue_pct") <= 80.0)
            .then(pl.lit("Class A"))
            .when(pl.col("cum_revenue_pct") <= 95.0)
            .then(pl.lit("Class B"))
            .otherwise(pl.lit("Class C"))
            .alias("abc_class")
        )

        # Summary by ABC Class
        abc_summary = (
            prod_abc.group_by("abc_class")
            .agg(
                [
                    pl.col("product_id").count().alias("product_count"),
                    pl.col("total_revenue").sum().alias("class_revenue"),
                ]
            )
            .sort("abc_class")
        )

        summaries = []
        for row in abc_summary.to_dicts():
            p_count = row["product_count"]
            c_rev = row["class_revenue"]
            summaries.append(
                ABCCategorySummary(
                    category_class=row["abc_class"],
                    product_count=p_count,
                    product_pct=float(np.round(p_count / n_prods * 100.0, 2)),
                    total_revenue=float(np.round(c_rev, 2)),
                    revenue_pct=float(np.round(c_rev / total_sum * 100.0, 2)),
                )
            )

        return prod_abc, summaries
