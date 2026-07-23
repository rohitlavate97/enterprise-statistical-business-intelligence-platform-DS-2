"""Tests for data pipelines: loaders, validation, cleaning, and performance benchmarks."""

from pathlib import Path
import polars as pl
import pytest
from config.settings import GeneratorSettings
from core.generator.main import SyntheticDataGenerator
from pipelines.benchmarks import DataEngineBenchmark
from pipelines.cleaning import DataCleaner
from pipelines.loaders import DataLoader
from pipelines.validation import DataValidator


@pytest.fixture
def populated_data_dir(tmp_path: Path) -> Path:
    """Fixture providing a directory populated with synthetic Parquet files."""
    config = GeneratorSettings(
        seed=42,
        n_customers=50,
        n_products=10,
        n_stores=3,
        n_employees=5,
        n_orders=200,
        output_dir=tmp_path / "raw_data",
    )
    gen = SyntheticDataGenerator(config)
    gen.generate_and_save()
    return config.output_dir


def test_data_loader_lazyframes(populated_data_dir: Path) -> None:
    """Assert DataLoader correctly loads scan_parquet LazyFrames."""
    loader = DataLoader(populated_data_dir)
    lazy_tables = loader.load_all_lazy()

    assert "orders" in lazy_tables
    orders_lf = lazy_tables["orders"]

    # Query plan inspection
    plan = loader.inspect_query_plan(orders_lf)
    assert isinstance(plan, str)
    assert len(plan) > 0

    df = loader.execute_analytics_query(orders_lf)
    assert isinstance(df, pl.DataFrame)
    assert df.height == 200


def test_data_validator(populated_data_dir: Path) -> None:
    """Assert DataValidator correctly flags valid data and catches defect constraints."""
    loader = DataLoader(populated_data_dir)
    validator = DataValidator()

    cust_lf = loader.get_lazyframe("customers")
    res_cust = validator.validate_customers(cust_lf)
    assert res_cust.is_valid
    assert res_cust.duplicate_rows == 0

    orders_lf = loader.get_lazyframe("orders")
    res_ord = validator.validate_orders(orders_lf)
    assert res_ord.is_valid


def test_data_cleaner() -> None:
    """Assert DataCleaner trims strings and parses date columns."""
    df_raw = pl.DataFrame(
        {
            "customer_id": [" CUST-001 ", "CUST-002"],
            "signup_date": ["2023-01-15", "2023-02-20"],
        }
    )
    cleaner = DataCleaner()
    df_clean = cleaner.clean_table(df_raw, key_col="customer_id").collect()

    assert set(df_clean["customer_id"].to_list()) == {"CUST-001", "CUST-002"}
    assert df_clean["signup_date"].dtype == pl.Date


def test_benchmark_suite(populated_data_dir: Path) -> None:
    """Assert DataEngineBenchmark executes groupby comparison metrics."""
    loader = DataLoader(populated_data_dir)
    orders_df = loader.get_lazyframe("orders").collect()

    benchmark = DataEngineBenchmark()
    results = benchmark.benchmark_groupby_agg(orders_df)

    assert len(results) >= 2
    engines = [r.engine for r in results]
    assert "Polars Eager" in engines
    assert "Polars Lazy" in engines
