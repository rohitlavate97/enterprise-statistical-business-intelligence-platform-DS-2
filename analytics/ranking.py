"""Sample-size-aware Store and Regional ranking engine incorporating empirical Bayesian shrinkage."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


@dataclass
class RankedEntity:
    """Dataclass encapsulating store/regional ranking, raw metric, shrunk metric, and sample size caveat."""

    rank: int
    entity_id: str
    sample_size: int
    raw_metric: float
    shrunk_metric: float
    has_small_sample_caveat: bool
    caveat_note: str


class SampleSizeAwareRanker:
    """Store and Regional Performance Ranker applying Bayesian shrinkage to penalize small-sample variance spikes."""

    def rank_stores_by_performance(
        self,
        orders_df: pl.DataFrame | pl.LazyFrame,
        min_sample_threshold: int = 100,
        m_weight: float = 50.0,
    ) -> list[RankedEntity]:
        """Rank stores by Average Order Value (AOV) or Profitability applying m-estimate Bayesian smoothing."""
        df = orders_df.collect() if isinstance(orders_df, pl.LazyFrame) else orders_df

        store_stats = (
            df.group_by("store_id")
            .agg(
                [
                    pl.col("order_id").count().alias("n_orders"),
                    pl.col("total_amount").mean().alias("raw_aov"),
                    pl.col("total_amount").sum().alias("total_rev"),
                ]
            )
            .sort("total_rev", descending=True)
        )

        global_aov = float(df["total_amount"].mean())

        ranked = []
        # Calculate Bayesian Shrunk Metric: (n * raw_aov + m * global_aov) / (n + m)
        for row in store_stats.to_dicts():
            n = row["n_orders"]
            raw_val = float(row["raw_aov"])
            shrunk_val = (n * raw_val + m_weight * global_aov) / (n + m_weight)

            has_caveat = n < min_sample_threshold
            note = (
                f"CAVEAT: Small sample size (N={n} < {min_sample_threshold}). "
                f"Rank adjusted toward global baseline mean (${global_aov:.2f}) via Bayesian shrinkage."
                if has_caveat
                else f"Robust sample size (N={n} >= {min_sample_threshold})."
            )

            ranked.append(
                {
                    "entity_id": row["store_id"],
                    "sample_size": n,
                    "raw_metric": raw_val,
                    "shrunk_metric": shrunk_val,
                    "has_small_sample_caveat": has_caveat,
                    "caveat_note": note,
                }
            )

        # Sort by Bayesian shrunk metric descending
        ranked.sort(key=lambda x: x["shrunk_metric"], reverse=True)

        results = []
        for i, item in enumerate(ranked):
            results.append(
                RankedEntity(
                    rank=i + 1,
                    entity_id=item["entity_id"],
                    sample_size=item["sample_size"],
                    raw_metric=float(np.round(item["raw_metric"], 2)),
                    shrunk_metric=float(np.round(item["shrunk_metric"], 2)),
                    has_small_sample_caveat=item["has_small_sample_caveat"],
                    caveat_note=item["caveat_note"],
                )
            )

        return results
