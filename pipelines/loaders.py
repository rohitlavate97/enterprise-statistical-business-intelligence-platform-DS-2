"""Polars LazyFrame data ingestion and query plan inspection layer."""

from pathlib import Path
from typing import Any
import polars as pl
from config.settings import GeneratorSettings, settings


class DataLoader:
    """Enterprise Polars LazyFrame data loader supporting scan_parquet and query plan optimization."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else settings.generator.output_dir

    def get_lazyframe(self, table_name: str) -> pl.LazyFrame:
        """Scan a parquet file lazy table into a Polars LazyFrame."""
        file_path = self.data_dir / f"{table_name}.parquet"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Parquet table '{table_name}' not found at {file_path}. Run synthetic generator first."
            )
        return pl.scan_parquet(file_path)

    def load_all_lazy(self) -> dict[str, pl.LazyFrame]:
        """Scan all 12 platform tables lazily."""
        tables = [
            "customers",
            "products",
            "stores",
            "employees",
            "holidays",
            "weather",
            "orders",
            "order_items",
            "campaigns",
            "discounts",
            "returns",
            "inventory",
        ]
        return {table: self.get_lazyframe(table) for table in tables}

    def inspect_query_plan(self, lazy_query: pl.LazyFrame, optimized: bool = True) -> str:
        """Inspect and return the physical/logical execution plan for a Polars query."""
        return lazy_query.explain(optimized=optimized)

    def execute_analytics_query(self, lazy_query: pl.LazyFrame, streaming: bool = False) -> pl.DataFrame:
        """Collect LazyFrame into eager DataFrame, optionally enabling Polars streaming engine."""
        if streaming:
            return lazy_query.collect(streaming=True)
        return lazy_query.collect()
