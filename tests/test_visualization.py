"""Smoke unit tests for visualization layer: dashboard builders, Plotly figures, and captions."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from forecasting.arima import ARIMAForecastResult
from statistics.experiments.reporting import ExperimentReport, MetricReport
from visualization.captions import ChartCaptionGenerator
from visualization.dashboards.correlation import CorrelationDashboardBuilder
from visualization.dashboards.executive import ExecutiveDashboardBuilder
from visualization.dashboards.experiment import ExperimentDashboardBuilder
from visualization.dashboards.forecast import ForecastDashboardBuilder
from visualization.dashboards.revenue import RevenueDashboardBuilder
from visualization.dashboards.statistical import StatisticalDashboardBuilder


@pytest.fixture
def sample_orders_df() -> pl.DataFrame:
    """Fixture providing sample order records."""
    return pl.DataFrame(
        {
            "order_id": [f"O-{i}" for i in range(1, 11)],
            "store_id": ["S-1"] * 5 + ["S-2"] * 5,
            "customer_id": [f"C-{i}" for i in range(1, 11)],
            "order_date": ["2024-01-01"] * 5 + ["2024-01-02"] * 5,
            "channel": ["In-Store"] * 5 + ["Online"] * 5,
            "total_amount": np.linspace(50, 500, 10).tolist(),
            "total_cost": np.linspace(30, 300, 10).tolist(),
            "net_profit": np.linspace(20, 200, 10).tolist(),
            "is_promo_applied": [True, False] * 5,
        }
    )


@pytest.fixture
def sample_stores_df() -> pl.DataFrame:
    """Fixture providing sample store records."""
    return pl.DataFrame(
        {
            "store_id": ["S-1", "S-2"],
            "region": ["North", "South"],
            "store_type": ["Flagship", "Express"],
            "sqft": [10000, 5000],
            "monthly_rent": [2000.0, 1000.0],
        }
    )


def test_executive_dashboard(sample_orders_df: pl.DataFrame, sample_stores_df: pl.DataFrame) -> None:
    """Assert ExecutiveDashboardBuilder generates valid Plotly figures."""
    builder = ExecutiveDashboardBuilder()
    fig_kpi = builder.build_kpi_cards(10000.0, 4000.0, 40.0, 250.0)
    assert isinstance(fig_kpi, go.Figure)

    fig_tree = builder.build_revenue_treemap(sample_orders_df, sample_stores_df)
    assert isinstance(fig_tree, go.Figure)


def test_revenue_dashboard(sample_orders_df: pl.DataFrame) -> None:
    """Assert RevenueDashboardBuilder generates valid trend and sunburst figures."""
    builder = RevenueDashboardBuilder()
    fig_trend = builder.build_daily_revenue_trend(sample_orders_df)
    assert isinstance(fig_trend, go.Figure)

    fig_sun = builder.build_channel_breakdown_sunburst(sample_orders_df)
    assert isinstance(fig_sun, go.Figure)


def test_forecast_dashboard() -> None:
    """Assert ForecastDashboardBuilder generates valid prediction interval plot."""
    builder = ForecastDashboardBuilder()
    dummy_res = ARIMAForecastResult(
        model_order=(1, 1, 1),
        seasonal_order=None,
        aic=120.0,
        bic=125.0,
        forecast_values=[100.0, 102.0, 104.0],
        ci_lower=[90.0, 91.0, 92.0],
        ci_upper=[110.0, 113.0, 116.0],
        horizon=3,
        interpretation="Test",
    )

    fig = builder.build_forecast_plot(["D1", "D2"], [95.0, 98.0], ["D3", "D4", "D5"], dummy_res)
    assert isinstance(fig, go.Figure)


def test_statistical_dashboard() -> None:
    """Assert StatisticalDashboardBuilder generates Q-Q plot."""
    builder = StatisticalDashboardBuilder()
    residuals = np.random.default_rng(42).normal(0, 1, 50).tolist()
    fig_qq = builder.build_residual_qq_plot(residuals)
    assert isinstance(fig_qq, go.Figure)


def test_correlation_dashboard(sample_orders_df: pl.DataFrame) -> None:
    """Assert CorrelationDashboardBuilder generates heatmap."""
    builder = CorrelationDashboardBuilder()
    fig = builder.build_correlation_heatmap(sample_orders_df)
    assert isinstance(fig, go.Figure)


def test_experiment_dashboard() -> None:
    """Assert ExperimentDashboardBuilder generates A/B test forest plot."""
    builder = ExperimentDashboardBuilder()
    report = ExperimentReport(
        experiment_name="UI Test",
        correction_method="FDR",
        alpha=0.05,
        metric_reports=[
            MetricReport("Conversion", 0.01, 0.02, True, "Lift: +10%", "Interp"),
        ],
        overall_recommendation="LAUNCH",
    )

    fig = builder.build_experiment_ci_plot(report)
    assert isinstance(fig, go.Figure)


def test_chart_caption_generator() -> None:
    """Assert ChartCaptionGenerator creates plain-language captions."""
    gen = ChartCaptionGenerator()
    caption = gen.get_forecast_caption()
    assert len(caption.chart_title) > 0
    assert len(caption.common_misinterpretation_warning) > 0
