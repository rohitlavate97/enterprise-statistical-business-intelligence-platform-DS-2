"""Configuration settings for Enterprise Statistical Business Intelligence Platform."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GeneratorSettings(BaseSettings):
    """Configuration for synthetic data generation."""

    model_config = SettingsConfigDict(env_prefix="BI_GEN_", case_sensitive=False)

    seed: int = Field(default=42, description="Random seed for reproducibility")
    n_customers: int = Field(default=10000, description="Number of customer records")
    n_products: int = Field(default=500, description="Number of product records")
    n_stores: int = Field(default=50, description="Number of store records")
    n_employees: int = Field(default=500, description="Number of employee records")
    n_orders: int = Field(default=150000, description="Number of transaction orders")
    n_campaigns: int = Field(default=20, description="Number of marketing campaigns")
    
    start_date: str = Field(default="2023-01-01", description="Start date (YYYY-MM-DD)")
    end_date: str = Field(default="2024-12-31", description="End date (YYYY-MM-DD)")

    output_dir: Path = Field(
        default=Path("data/raw"), description="Directory where raw Parquet files are stored"
    )


class Settings(BaseSettings):
    """Global application settings."""

    app_name: str = "Enterprise Statistical BI Platform"
    environment: str = "development"
    debug: bool = True
    
    generator: GeneratorSettings = Field(default_factory=GeneratorSettings)


settings = Settings()
