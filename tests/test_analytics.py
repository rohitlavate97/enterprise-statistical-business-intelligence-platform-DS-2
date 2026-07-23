"""Unit tests for business analytics KPIs, Bayesian store ranker, and inventory risk analyzer."""

import polars as pl
import pytest
from analytics.inventory_risk import InventoryRiskAnalyzer
from analytics.kpis import BusinessKPICalculator
from analytics.ranking import SampleSizeAwareRanker


@pytest.fixture
def mock_orders_data() -> pl.DataFrame:
    """Fixture providing sample order records with hand-calculable KPI totals."""
    return pl.DataFrame(
        {
            "order_id": ["O-1", "O-2", "O-3", "O-4"],
            "customer_id": ["C-1", "C-1", "C-2", "C-3"],
            "store_id": ["S-1", "S-1", "S-1", "S-2"],
            "total_amount": [100.0, 200.0, 300.0, 400.0],  # Total = 1000, AOV = 250
            "total_cost": [60.0, 120.0, 180.0, 240.0],  # Total Cost = 600
            "net_profit": [40.0, 80.0, 120.0, 160.0],  # Total Profit = 400, Margin = 40%
        }
    )


def test_business_kpi_calculator(mock_orders_data: pl.DataFrame) -> None:
    """Assert BusinessKPICalculator matches expected hand-calculated values."""
    calc = BusinessKPICalculator()

    rev_metrics = calc.calculate_revenue_metrics(mock_orders_data)
    assert rev_metrics["total_revenue"].value == 1000.0
    assert rev_metrics["net_profit"].value == 400.0
    assert rev_metrics["profit_margin_pct"].value == 40.0
    assert rev_metrics["average_order_value"].value == 250.0

    cust_metrics = calc.calculate_customer_metrics(mock_orders_data)
    # 3 unique customers (C-1, C-2, C-3), 1 repeat customer (C-1) -> 1/3 = 33.33%
    assert cust_metrics["repeat_customer_rate"].value == pytest.approx(33.33, abs=1e-2)
    # Total spend = 1000 / 3 = 333.33
    assert cust_metrics["historical_clv"].value == pytest.approx(333.33, abs=1e-2)


def test_sample_size_aware_ranker(mock_orders_data: pl.DataFrame) -> None:
    """Assert SampleSizeAwareRanker penalizes small-sample variance via Bayesian shrinkage."""
    ranker = SampleSizeAwareRanker()
    ranked = ranker.rank_stores_by_performance(mock_orders_data, min_sample_threshold=5, m_weight=10.0)

    assert len(ranked) == 2
    for item in ranked:
        assert item.has_small_sample_caveat is True
        assert "CAVEAT" in item.caveat_note


def test_inventory_risk_analyzer() -> None:
    """Assert InventoryRiskAnalyzer calculates turnover and Monte Carlo stockout probability."""
    inv = pl.DataFrame(
        {
            "inventory_id": ["INV-1", "INV-2"],
            "store_id": ["S-1", "S-1"],
            "product_id": ["P-1", "P-2"],
            "stock_on_hand": [50, 10],
            "reorder_point": [20, 15],
            "is_below_reorder": [False, True],
        }
    )
    items = pl.DataFrame({"line_cost": [100.0, 150.0, 200.0]})

    analyzer = InventoryRiskAnalyzer()
    res = analyzer.evaluate_inventory_risk(inv, items, n_simulations=500)

    assert res.total_skus == 2
    assert res.skus_below_reorder_point == 1
    assert res.stockout_risk_pct == 50.0
    assert res.inventory_turnover_ratio > 0.0
    assert 0.0 <= res.monte_carlo_simulated_stockout_prob <= 1.0
