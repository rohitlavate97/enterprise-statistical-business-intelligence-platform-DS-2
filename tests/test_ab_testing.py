"""Unit tests for A/B testing framework: power calculator, test selector, and multi-metric reporter."""

import numpy as np
import polars as pl
import pytest
from statistics.experiments.dashboard_data import ExperimentDashboardDataLoader
from statistics.experiments.power import PowerCalculator
from statistics.experiments.reporting import ExperimentReporter
from statistics.experiments.selection import ExperimentTestSelector


def test_power_calculator() -> None:
    """Validate sample size calculation for continuous and proportion metrics."""
    calc = PowerCalculator()

    # Continuous metric
    res_cont = calc.calculate_sample_size_continuous(
        baseline_mean=50.0, baseline_std=15.0, mde_relative=0.05, target_power=0.80
    )
    assert res_cont.required_sample_size_per_group > 500
    assert res_cont.metric_type == "continuous"

    # Conversion rate proportion
    res_prop = calc.calculate_sample_size_proportion(
        baseline_conversion_rate=0.10, mde_relative=0.10, target_power=0.80
    )
    assert res_prop.required_sample_size_per_group > 5000
    assert res_prop.metric_type == "proportion"


def test_experiment_test_selector_binary_and_continuous() -> None:
    """Validate test selection engine on conversion rate and revenue metrics."""
    selector = ExperimentTestSelector()

    # 1. Binary metric (Conversion Rate)
    res_bin = selector.evaluate_binary_metric(
        control_conversions=200,
        control_total=2000,
        treatment_conversions=260,
        treatment_total=2000,
    )
    assert res_bin.is_rejected is True
    assert res_bin.relative_lift == pytest.approx(0.30, abs=1e-2)
    assert res_bin.ci_lower < res_bin.ci_upper

    # 2. Continuous metric (Order Value)
    rng = np.random.default_rng(42)
    control_vals = rng.normal(loc=40.0, scale=10.0, size=300)
    treatment_vals = rng.normal(loc=45.0, scale=10.0, size=300)

    res_cont = selector.evaluate_continuous_metric(control_vals, treatment_vals)
    assert res_cont.is_rejected is True


def test_experiment_reporter_multi_metric_fdr() -> None:
    """Validate multi-metric evaluation with Benjamini-Hochberg correction."""
    reporter = ExperimentReporter()
    rng = np.random.default_rng(42)

    evals = [
        {
            "metric_name": "Conversion Rate",
            "type": "binary",
            "control_conversions": 100,
            "control_total": 1000,
            "treatment_conversions": 140,
            "treatment_total": 1000,
        },
        {
            "metric_name": "Average Order Value",
            "type": "continuous",
            "control_data": rng.normal(50, 10, 200),
            "treatment_data": rng.normal(56, 10, 200),
        },
    ]

    report = reporter.evaluate_experiment("Checkout Redesign A/B Test", evals)
    assert len(report.metric_reports) == 2
    assert "LAUNCH TREATMENT" in report.overall_recommendation

    # Test dashboard data layer conversion
    formatter = ExperimentDashboardDataLoader()
    df_dash = formatter.format_report_to_dataframe(report)
    assert isinstance(df_dash, pl.DataFrame)
    assert df_dash.height == 2
