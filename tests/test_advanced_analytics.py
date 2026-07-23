"""Unit tests for advanced analytics: RFM segmentation, ABC Pareto, price elasticity, promotion DiD, and store efficiency."""

import numpy as np
import polars as pl
import pytest
from analytics.pareto import ParetoAnalysisEngine
from analytics.price_sensitivity import PriceSensitivityAnalyzer
from analytics.promotion_impact import PromotionImpactAnalyzer
from analytics.segmentation import RFMSegmentationEngine
from analytics.store_performance import StorePerformanceAnalyzer


def test_rfm_segmentation_engine() -> None:
    """Validate RFM scoring and customer segment output."""
    dates = ["2024-12-01"] * 10 + ["2024-06-01"] * 10
    custs = [f"C-{i}" for i in range(1, 21)]

    orders = pl.DataFrame(
        {
            "order_id": [f"O-{i}" for i in range(1, 21)],
            "customer_id": custs,
            "order_date": dates,
            "total_amount": np.linspace(10, 500, 20).tolist(),
        }
    )

    engine = RFMSegmentationEngine()
    df_rfm, summaries = engine.compute_rfm_segments(orders, reference_date="2025-01-01")

    assert df_rfm.height == 20
    assert "rfm_segment" in df_rfm.columns
    assert len(summaries) > 0


def test_pareto_analysis_engine() -> None:
    """Validate ABC Pareto 80/15/5 revenue classification."""
    items = pl.DataFrame(
        {
            "product_id": ["P-1", "P-2", "P-3", "P-4", "P-5"],
            "line_subtotal": [800.0, 150.0, 30.0, 15.0, 5.0],  # Total = 1000
        }
    )

    engine = ParetoAnalysisEngine()
    df_abc, summaries = engine.compute_abc_classification(items)

    assert df_abc.height == 5
    p1_class = df_abc.filter(pl.col("product_id") == "P-1")["abc_class"][0]
    assert p1_class == "Class A"
    assert len(summaries) == 3


def test_price_sensitivity_analyzer() -> None:
    """Validate log-log price elasticity curve fitting."""
    prices = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    # Elastic demand: quantity drops faster than price increases
    quantities = [100.0, 75.0, 55.0, 40.0, 28.0, 18.0]

    analyzer = PriceSensitivityAnalyzer()
    res = analyzer.analyze_price_elasticity(prices, quantities, category_name="Electronics")

    assert res.price_elasticity < 0.0
    assert res.is_elastic is True
    assert res.r_squared > 0.90


def test_promotion_impact_did_analyzer() -> None:
    """Validate Difference-in-Differences quasi-experimental promotion lift."""
    # Treatment group (+50 lift, minus +10 baseline trend = +40 true causal lift)
    tb = [100.0] * 30
    ta = [150.0] * 30

    # Control group (+10 baseline trend)
    cb = [100.0] * 30
    ca = [110.0] * 30

    analyzer = PromotionImpactAnalyzer()
    res = analyzer.evaluate_promotion_impact(
        treatment_before=tb,
        treatment_after=ta,
        control_before=cb,
        control_after=ca,
        promo_name="Black Friday",
    )

    assert res.raw_before_after_lift == 50.0
    assert res.diff_in_diff_causal_lift == 40.0
    assert res.is_statistically_significant is True


def test_store_performance_analyzer() -> None:
    """Validate store efficiency metrics (Revenue/SqFt, Profit/Employee)."""
    stores = pl.DataFrame(
        {
            "store_id": ["S-1"],
            "region": ["North"],
            "store_type": ["Flagship"],
            "sqft": [10000],
            "monthly_rent": [2000.0],
        }
    )
    orders = pl.DataFrame({"store_id": ["S-1"], "total_amount": [50000.0], "net_profit": [20000.0]})
    employees = pl.DataFrame({"store_id": ["S-1"] * 5, "employee_id": [f"E-{i}" for i in range(5)]})

    analyzer = StorePerformanceAnalyzer()
    metrics = analyzer.analyze_store_efficiency(stores, orders, employees)

    assert len(metrics) == 1
    m = metrics[0]
    assert m.revenue_per_sqft == 5.0  # 50,000 / 10,000
    assert m.profit_per_employee == 4000.0  # 20,000 / 5
