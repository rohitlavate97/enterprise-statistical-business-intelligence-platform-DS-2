"""Data cleaning pipeline for deduplication, type casting, and null handling in Polars."""

import polars as pl


class DataCleaner:
    """Enterprise Polars Data Cleaning pipeline."""

    def clean_table(self, df: pl.DataFrame | pl.LazyFrame, key_col: str | None = None) -> pl.LazyFrame:
        """Clean LazyFrame or DataFrame by trimming strings, deduplicating, and casting dates."""
        lazy_df = df.lazy() if isinstance(df, pl.DataFrame) else df

        # Deduplicate if key column provided
        if key_col:
            lazy_df = lazy_df.unique(subset=[key_col], keep="first")

        # Trim string columns
        schema = lazy_df.collect_schema()
        str_cols = [col for col, dtype in schema.items() if dtype == pl.String]
        
        if str_cols:
            lazy_df = lazy_df.with_columns([pl.col(c).str.strip_chars() for c in str_cols])

        # Cast date string columns to pl.Date if matching ISO pattern
        for col in schema.keys():
            if "date" in col.lower() and schema[col] == pl.String:
                lazy_df = lazy_df.with_columns(pl.col(col).str.to_date("%Y-%m-%d", strict=False))

        return lazy_df
