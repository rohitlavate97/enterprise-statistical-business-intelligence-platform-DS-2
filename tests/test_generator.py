"""Tests for synthetic data generator reproducibility, schema integrity, and ground-truth validation."""

from pathlib import Path
import polars as pl
import pytest
from config.settings import GeneratorSettings
from core.generator.main import SyntheticDataGenerator


@pytest.fixture
def test_config(tmp_path: Path) -> GeneratorSettings:
    """Fixture providing small test dataset configuration."""
    return GeneratorSettings(
        seed=42,
        n_customers=100,
        n_products=20,
        n_stores=5,
        n_employees=10,
        n_orders=500,
        n_campaigns=3,
        start_date="2024-01-01",
        end_date="2024-01-31",
        output_dir=tmp_path / "raw_data",
    )


def test_generator_reproducibility(test_config: GeneratorSettings) -> None:
    """Assert that running the generator with the same seed produces identical DataFrames."""
    gen1 = SyntheticDataGenerator(test_config)
    data1 = gen1.generate_all()

    gen2 = SyntheticDataGenerator(test_config)
    data2 = gen2.generate_all()

    for table_name in data1:
        assert table_name in data2
        df1 = data1[table_name]
        df2 = data2[table_name]
        assert df1.equals(df2), f"Table {table_name} differed across identical seed runs!"


def test_table_schemas_and_row_counts(test_config: GeneratorSettings) -> None:
    """Assert all tables are populated with expected schemas and non-empty rows."""
    gen = SyntheticDataGenerator(test_config)
    data = gen.generate_all()

    expected_tables = [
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

    for table in expected_tables:
        assert table in data, f"Missing table: {table}"
        assert data[table].height > 0, f"Table {table} was empty!"

    # Check key primary keys exist
    assert "customer_id" in data["customers"].columns
    assert "product_id" in data["products"].columns
    assert "store_id" in data["stores"].columns
    assert "order_id" in data["orders"].columns
    assert "item_id" in data["order_items"].columns


def test_engineered_ground_truth_promotion_lift(test_config: GeneratorSettings) -> None:
    """Assert that orders with promo applied have higher average item quantity (ground truth effect)."""
    gen = SyntheticDataGenerator(test_config)
    data = gen.generate_all()

    orders = data["orders"]
    items = data["order_items"]

    joined = items.join(orders, on="order_id")
    
    promo_avg_qty = joined.filter(pl.col("is_promo_applied") == True)["quantity"].mean()
    non_promo_avg_qty = joined.filter(pl.col("is_promo_applied") == False)["quantity"].mean()

    assert promo_avg_qty is not None and non_promo_avg_qty is not None
    assert promo_avg_qty > non_promo_avg_qty, (
        f"Promo avg quantity ({promo_avg_qty:.2f}) should exceed non-promo avg ({non_promo_avg_qty:.2f})"
    )


def test_generate_and_save_parquet(test_config: GeneratorSettings) -> None:
    """Assert that generate_and_save writes valid Parquet files to disk."""
    gen = SyntheticDataGenerator(test_config)
    saved_paths = gen.generate_and_save()

    for table_name, path in saved_paths.items():
        assert path.exists(), f"File for {table_name} does not exist at {path}"
        df_read = pl.read_parquet(path)
        assert df_read.height > 0
