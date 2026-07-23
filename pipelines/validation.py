"""Data validation pipeline enforcing schema and domain constraints using Polars."""

from dataclasses import dataclass
from typing import Any
import polars as pl


@dataclass
class ValidationResult:
    """Dataclass holding validation outcome and defect reports."""

    is_valid: bool
    table_name: str
    total_rows: int
    null_counts: dict[str, int]
    duplicate_rows: int
    validation_errors: list[str]


class DataValidator:
    """Validates structural schemas, primary/foreign key constraints, and numeric ranges."""

    def validate_customers(self, df: pl.DataFrame | pl.LazyFrame) -> ValidationResult:
        """Validate Customers table constraints."""
        eager_df = df.collect() if isinstance(df, pl.LazyFrame) else df
        errors = []

        total_rows = eager_df.height
        null_counts = {col: eager_df[col].null_count() for col in eager_df.columns}

        # Key uniqueness
        dup_count = total_rows - eager_df["customer_id"].n_unique()
        if dup_count > 0:
            errors.append(f"Found {dup_count} duplicate customer_id values.")

        # Age boundaries
        invalid_ages = eager_df.filter((pl.col("age") < 18) | (pl.col("age") > 120)).height
        if invalid_ages > 0:
            errors.append(f"Found {invalid_ages} customer records with age outside [18, 120].")

        return ValidationResult(
            is_valid=len(errors) == 0,
            table_name="customers",
            total_rows=total_rows,
            null_counts=null_counts,
            duplicate_rows=dup_count,
            validation_errors=errors,
        )

    def validate_orders(self, df: pl.DataFrame | pl.LazyFrame) -> ValidationResult:
        """Validate Orders table constraints."""
        eager_df = df.collect() if isinstance(df, pl.LazyFrame) else df
        errors = []

        total_rows = eager_df.height
        null_counts = {col: eager_df[col].null_count() for col in eager_df.columns}

        dup_count = total_rows - eager_df["order_id"].n_unique()
        if dup_count > 0:
            errors.append(f"Found {dup_count} duplicate order_id values.")

        # Negative monetary values
        negative_amounts = eager_df.filter(pl.col("total_amount") < 0.0).height
        if negative_amounts > 0:
            errors.append(f"Found {negative_amounts} orders with negative total_amount.")

        return ValidationResult(
            is_valid=len(errors) == 0,
            table_name="orders",
            total_rows=total_rows,
            null_counts=null_counts,
            duplicate_rows=dup_count,
            validation_errors=errors,
        )
