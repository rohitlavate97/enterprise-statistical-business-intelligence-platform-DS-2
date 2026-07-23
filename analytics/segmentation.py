"""Customer RFM (Recency, Frequency, Monetary) Segmentation module using Polars quantile binning."""

import datetime
from dataclasses import dataclass
from typing import Any
import polars as pl


@dataclass
class CustomerSegmentSummary:
    """Dataclass encapsulating segment metrics."""

    segment_name: str
    customer_count: int
    customer_pct: float
    avg_recency_days: float
    avg_frequency_orders: float
    avg_monetary_spend: float


class RFMSegmentationEngine:
    """Calculates RFM scores (1-5 scale) and assigns strategic customer segments."""

    def compute_rfm_segments(
        self,
        orders_df: pl.DataFrame | pl.LazyFrame,
        reference_date: str = "2025-01-01",
    ) -> tuple[pl.DataFrame, list[CustomerSegmentSummary]]:
        """Compute Recency (days), Frequency (order count), and Monetary (total spend) per customer."""
        df = orders_df.collect() if isinstance(orders_df, pl.LazyFrame) else orders_df
        ref_dt = datetime.date.fromisoformat(reference_date)

        # Parse date column if string
        if df["order_date"].dtype == pl.String:
            df = df.with_columns(pl.col("order_date").str.to_date("%Y-%m-%d"))

        rfm_raw = df.group_by("customer_id").agg(
            [
                (pl.lit(ref_dt) - pl.col("order_date").max()).dt.total_days().alias("recency_days"),
                pl.col("order_id").count().alias("frequency"),
                pl.col("total_amount").sum().alias("monetary"),
            ]
        )

        n_cust = rfm_raw.height
        if n_cust == 0:
            raise ValueError("Orders dataset cannot be empty.")

        # Quantile binning into scores 1 to 5
        # Recency: lower days = higher score (5 is best)
        rfm_scored = rfm_raw.with_columns(
            [
                pl.col("recency_days").qcut(5, labels=["5", "4", "3", "2", "1"], allow_duplicates=True).cast(pl.Int64).alias("R_score"),
                pl.col("frequency").rank("dense").qcut(5, labels=["1", "2", "3", "4", "5"], allow_duplicates=True).cast(pl.Int64).alias("F_score"),
                pl.col("monetary").qcut(5, labels=["1", "2", "3", "4", "5"], allow_duplicates=True).cast(pl.Int64).alias("M_score"),
            ]
        )

        # Assign Customer Segment Labels based on R and F scores
        rfm_segmented = rfm_scored.with_columns(
            pl.when((pl.col("R_score") >= 4) & (pl.col("F_score") >= 4))
            .then(pl.lit("Champions"))
            .when((pl.col("R_score") >= 3) & (pl.col("F_score") >= 3))
            .then(pl.lit("Loyal Customers"))
            .when((pl.col("R_score") >= 4) & (pl.col("F_score") < 3))
            .then(pl.lit("Recent Customers"))
            .when((pl.col("R_score") < 2) & (pl.col("F_score") >= 4))
            .then(pl.lit("At Risk"))
            .when((pl.col("R_score") < 2) & (pl.col("F_score") < 2))
            .then(pl.lit("Lost Customers"))
            .otherwise(pl.lit("Needs Attention"))
            .alias("rfm_segment")
        )

        # Segment level aggregations
        seg_agg = rfm_segmented.group_by("rfm_segment").agg(
            [
                pl.col("customer_id").count().alias("customer_count"),
                pl.col("recency_days").mean().alias("avg_recency"),
                pl.col("frequency").mean().alias("avg_frequency"),
                pl.col("monetary").mean().alias("avg_monetary"),
            ]
        )

        summaries = []
        for row in seg_agg.to_dicts():
            count = row["customer_count"]
            pct = float(count / n_cust * 100.0)
            summaries.append(
                CustomerSegmentSummary(
                    segment_name=row["rfm_segment"],
                    customer_count=count,
                    customer_pct=float(round(pct, 2)),
                    avg_recency_days=float(round(row["avg_recency"], 1)),
                    avg_frequency_orders=float(round(row["avg_frequency"], 2)),
                    avg_monetary_spend=float(round(row["avg_monetary"], 2)),
                )
            )

        return rfm_segmented, summaries
