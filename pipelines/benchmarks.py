"""Polars vs. Pandas performance benchmark suite evaluating execution time and memory usage."""

import time
from dataclasses import dataclass
from typing import Any
import polars as pl


@dataclass
class BenchmarkResult:
    """Dataclass storing benchmark execution metrics."""

    operation: str
    engine: str
    execution_time_sec: float
    rows_processed: int
    notes: str


class DataEngineBenchmark:
    """Benchmarking suite comparing Polars (Lazy & Eager) against Pandas/pure operations."""

    def benchmark_groupby_agg(self, orders_df: pl.DataFrame) -> list[BenchmarkResult]:
        """Benchmark multi-column group-by aggregation: Store + Channel revenue summary."""
        results = []
        n_rows = orders_df.height

        # 1. Polars Eager
        t0 = time.perf_counter()
        pl_res = orders_df.group_by(["store_id", "channel"]).agg(
            [
                pl.col("total_amount").sum().alias("total_revenue"),
                pl.col("total_amount").mean().alias("avg_order_val"),
                pl.col("order_id").count().alias("order_count"),
            ]
        )
        t_polars_eager = time.perf_counter() - t0
        results.append(
            BenchmarkResult(
                operation="GroupBy Aggregation",
                engine="Polars Eager",
                execution_time_sec=t_polars_eager,
                rows_processed=n_rows,
                notes="Uses SIMD multithreaded expression engine",
            )
        )

        # 2. Polars Lazy
        lazy_orders = orders_df.lazy()
        t0 = time.perf_counter()
        lazy_query = lazy_orders.group_by(["store_id", "channel"]).agg(
            [
                pl.col("total_amount").sum().alias("total_revenue"),
                pl.col("total_amount").mean().alias("avg_order_val"),
                pl.col("order_id").count().alias("order_count"),
            ]
        )
        _ = lazy_query.collect()
        t_polars_lazy = time.perf_counter() - t0
        results.append(
            BenchmarkResult(
                operation="GroupBy Aggregation",
                engine="Polars Lazy",
                execution_time_sec=t_polars_lazy,
                rows_processed=n_rows,
                notes="Optimized query plan with projection pushdown",
            )
        )

        # 3. Pandas (if available)
        try:
            pandas_df = orders_df.to_pandas()
            t0 = time.perf_counter()
            pd_res = pandas_df.groupby(["store_id", "channel"]).agg(
                total_revenue=("total_amount", "sum"),
                avg_order_val=("total_amount", "mean"),
                order_count=("order_id", "count"),
            )
            t_pandas = time.perf_counter() - t0
            results.append(
                BenchmarkResult(
                    operation="GroupBy Aggregation",
                    engine="Pandas",
                    execution_time_sec=t_pandas,
                    rows_processed=n_rows,
                    notes="Single-threaded GIL execution",
                )
            )
        except Exception as err:
            results.append(
                BenchmarkResult(
                    operation="GroupBy Aggregation",
                    engine="Pandas (Unavailable)",
                    execution_time_sec=0.0,
                    rows_processed=n_rows,
                    notes=f"Skipped due to env limitation: {err}",
                )
            )

        return results
