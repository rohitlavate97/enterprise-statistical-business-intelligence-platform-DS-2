"""Main synthetic dataset generator orchestrator."""

from pathlib import Path
import polars as pl
from config.settings import GeneratorSettings, settings
from core.generator.calendar import CalendarGenerator
from core.generator.dimensions import DimensionGenerator
from core.generator.seed import SeededRNG
from core.generator.tables import AuxiliaryTableGenerator
from core.generator.transactions import TransactionGenerator


class SyntheticDataGenerator:
    """Orchestrates creation of entire synthetic relational enterprise dataset."""

    def __init__(self, config: GeneratorSettings | None = None) -> None:
        self.config = config or settings.generator
        self.rng = SeededRNG(self.config.seed)
        
        self.dim_gen = DimensionGenerator(self.rng)
        self.cal_gen = CalendarGenerator(self.rng)
        self.txn_gen = TransactionGenerator(self.rng)
        self.aux_gen = AuxiliaryTableGenerator(self.rng)

    def generate_all(self) -> dict[str, pl.DataFrame]:
        """Generate all dataset tables as a dictionary of Polars DataFrames."""
        # 1. Dimensions
        customers_df = self.dim_gen.generate_customers(n=self.config.n_customers)
        products_df = self.dim_gen.generate_products(n=self.config.n_products)
        stores_df = self.dim_gen.generate_stores(n=self.config.n_stores)
        employees_df = self.dim_gen.generate_employees(stores_df=stores_df, n=self.config.n_employees)

        # 2. Calendar & Weather
        dates = self.cal_gen.generate_date_range(self.config.start_date, self.config.end_date)
        holidays_df = self.cal_gen.generate_holidays(dates)
        regions = sorted(stores_df["region"].unique().to_list())
        weather_df = self.cal_gen.generate_weather(dates, regions)

        # 3. Transactions
        orders_df, order_items_df = self.txn_gen.generate_orders_and_items(
            customers_df=customers_df,
            products_df=products_df,
            stores_df=stores_df,
            holidays_df=holidays_df,
            weather_df=weather_df,
            n_target_orders=self.config.n_orders,
        )

        # 4. Auxiliary tables
        campaigns_df = self.aux_gen.generate_campaigns(n=self.config.n_campaigns)
        discounts_df = self.aux_gen.generate_discounts()
        returns_df = self.aux_gen.generate_returns(orders_df, order_items_df)
        inventory_df = self.aux_gen.generate_inventory(stores_df, products_df)

        return {
            "customers": customers_df,
            "products": products_df,
            "stores": stores_df,
            "employees": employees_df,
            "holidays": holidays_df,
            "weather": weather_df,
            "orders": orders_df,
            "order_items": order_items_df,
            "campaigns": campaigns_df,
            "discounts": discounts_df,
            "returns": returns_df,
            "inventory": inventory_df,
        }

    def generate_and_save(self, output_dir: Path | str | None = None) -> dict[str, Path]:
        """Generate dataset and save all tables to Parquet files."""
        out_path = Path(output_dir) if output_dir else self.config.output_dir
        out_path.mkdir(parents=True, exist_ok=True)

        datasets = self.generate_all()
        saved_paths = {}

        for table_name, df in datasets.items():
            file_path = out_path / f"{table_name}.parquet"
            df.write_parquet(file_path)
            saved_paths[table_name] = file_path

        return saved_paths
