"""End-to-End (E2E) Master Integration Test Suite."""

import tempfile
import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from analytics.kpis import BusinessKPICalculator
from core.generator.main import SyntheticDataGenerator
from forecasting.arima import ARIMAForecaster
from pipelines.loaders import DataLoader
from statistics.assumptions.normality import NormalityChecker
from statistics.regression.ols import OLSRegressionEngine
from statistics.tests.ttest import TwoSampleTestEngine
from visualization.dashboards.executive import ExecutiveDashboardBuilder


def test_full_platform_e2e_pipeline() -> None:
    """Master E2E Test: Generator -> Pipeline -> Assumptions -> Hypothesis Test -> Regression -> Forecast -> Visualization."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Step 1: Synthetic Data Generation
        generator = SyntheticDataGenerator()
        dataset_paths = generator.generate_and_save(output_dir=tmp_dir)
        assert len(dataset_paths) == 12

        # Step 2: Polars LazyFrame Data Loader
        loader = DataLoader(data_dir=tmp_dir)
        orders_lf = loader.get_lazyframe("orders")
        orders_df = orders_lf.collect()
        assert orders_df.height > 0

        # Step 3: Assumption Checking (Normality)
        amounts = orders_df["subtotal"].to_numpy()
        normality_checker = NormalityChecker()
        norm_res = normality_checker.check_normality(amounts)
        assert norm_res.sample_size == len(amounts)

        # Step 4: Hypothesis Testing
        promo_orders = orders_df.filter(pl.col("is_promo_applied") == True)["subtotal"]
        regular_orders = orders_df.filter(pl.col("is_promo_applied") == False)["subtotal"]
        
        ttest_engine = TwoSampleTestEngine()
        hypo_res = ttest_engine.compare_independent_samples(promo_orders, regular_orders)
        assert hypo_res.p_value <= 1.0

        # Step 5: Regression Engine (OLS)
        ols_engine = OLSRegressionEngine()
        y = orders_df["total_amount"].to_numpy()
        X = orders_df["subtotal"].to_numpy()
        ols_res = ols_engine.fit(y=y, X=X, feature_names=["subtotal"])
        assert ols_res.diagnostics.r_squared > 0.80

        # Step 6: Time Series Forecasting (ARIMA)
        daily = orders_df.group_by("order_date").agg(pl.col("total_amount").sum().alias("rev")).sort("order_date")
        daily_rev = daily["rev"].to_numpy()

        forecaster = ARIMAForecaster()
        forecast_res = forecaster.fit_predict(train_data=daily_rev, horizon=5)
        assert forecast_res.horizon == 5
        assert len(forecast_res.forecast_values) == 5

        # Step 7: Business KPIs & Visualization Payload
        kpi_calc = BusinessKPICalculator()
        kpi_res = kpi_calc.calculate_revenue_metrics(orders_df)
        assert kpi_res["total_revenue"].value > 0

        builder = ExecutiveDashboardBuilder()
        fig = builder.build_kpi_cards(
            rev=kpi_res["total_revenue"].value,
            profit=kpi_res["net_profit"].value,
            margin_pct=kpi_res["profit_margin_pct"].value,
            aov=kpi_res["average_order_value"].value,
        )
        assert isinstance(fig, go.Figure)
