"""Unit tests and ground-truth validations for hypothesis testing modules."""

import numpy as np
import polars as pl
import pytest
from statistics.tests.anova import ANOVAEngine
from statistics.tests.chisquare import ChiSquareEngine
from statistics.tests.corrections import MultipleComparisonCorrector
from statistics.tests.ttest import TwoSampleTestEngine


def test_two_sample_test_ground_truth_promo_effect() -> None:
    """Validate that TwoSampleTestEngine reliably detects engineered +35% promo lift signal."""
    rng = np.random.default_rng(42)
    # Control group (N=200, mean=2.0)
    control = rng.poisson(lam=2.0, size=200)
    # Treatment group (+35% volume lift, mean=2.7)
    treatment = rng.poisson(lam=2.7, size=200)

    engine = TwoSampleTestEngine()
    result = engine.compare_independent_samples(treatment, control)

    assert result.is_rejected is True
    assert result.p_value < 0.001
    assert result.effect_size_val > 0.0


def test_false_positive_rate_control() -> None:
    """Validate that under the null hypothesis (no effect), false positive rate does not exceed nominal alpha=0.05."""
    rng = np.random.default_rng(42)
    engine = TwoSampleTestEngine()
    
    false_positives = 0
    num_trials = 100
    alpha = 0.05

    for _ in range(num_trials):
        group_a = rng.normal(loc=100.0, scale=15.0, size=50)
        group_b = rng.normal(loc=100.0, scale=15.0, size=50)
        res = engine.compare_independent_samples(group_a, group_b, alpha=alpha)
        if res.is_rejected:
            false_positives += 1

    fp_rate = false_positives / num_trials
    assert fp_rate <= 0.08  # Empirically within binomial sampling margin around alpha=0.05


def test_anova_engine_and_kruskal_fallback() -> None:
    """Validate ANOVAEngine on parametric and non-parametric group inputs."""
    rng = np.random.default_rng(42)
    
    # 1. Parametric groups (Normal)
    g1 = rng.normal(loc=10.0, scale=2.0, size=100)
    g2 = rng.normal(loc=12.0, scale=2.0, size=100)
    g3 = rng.normal(loc=14.0, scale=2.0, size=100)

    engine = ANOVAEngine()
    res_param = engine.compare_groups({"A": g1, "B": g2, "C": g3})
    assert res_param.is_rejected is True
    assert res_param.test_name == "One-Way Parametric ANOVA"
    assert res_param.post_hoc_summary is not None

    # 2. Non-parametric groups (Exponential -> non-normal)
    e1 = rng.exponential(scale=1.0, size=100)
    e2 = rng.exponential(scale=3.0, size=100)
    res_nonparam = engine.compare_groups({"Exp1": e1, "Exp2": e2})
    assert res_nonparam.test_name == "Kruskal-Wallis H-Test (Non-Parametric Fallback)"
    assert res_nonparam.assumptions_passed is False


def test_chisquare_expected_frequency_warning() -> None:
    """Validate ChiSquareEngine flags low expected counts (< 5)."""
    engine = ChiSquareEngine()
    
    # Valid contingency matrix with high counts
    matrix_valid = [[50, 30], [20, 40]]
    res_valid = engine.test_independence(matrix_valid)
    assert res_valid.has_low_expected_frequencies is False
    assert res_valid.cramers_v > 0.0

    # Low expected frequency table (count < 5 in some cells)
    matrix_low = [[3, 2], [1, 4]]
    res_low = engine.test_independence(matrix_low)
    assert res_low.has_low_expected_frequencies is True
    assert "WARNING" in res_low.interpretation


def test_multiple_comparison_corrector() -> None:
    """Validate Bonferroni and Benjamini-Hochberg adjustments."""
    p_vals = [0.001, 0.01, 0.035, 0.048, 0.15, 0.45]
    corrector = MultipleComparisonCorrector()

    res_bh = corrector.adjust_p_values(p_vals, method="benjamini-hochberg", alpha=0.05)
    assert res_bh.num_tests == 6
    assert res_bh.num_significant_adjusted <= res_bh.num_significant_raw

    res_bonf = corrector.adjust_p_values(p_vals, method="bonferroni", alpha=0.05)
    assert res_bonf.adjusted_p_values[0] == pytest.approx(0.006, abs=1e-4)
