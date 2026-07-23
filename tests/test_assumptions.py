"""Tests for descriptive statistics and assumption-checking utilities."""

import numpy as np
import pytest
from scipy import stats
from statistics.assumptions.correlation import CorrelationSelector
from statistics.assumptions.homogeneity import HomogeneityChecker
from statistics.assumptions.normality import NormalityChecker
from statistics.descriptive import DescriptiveStatistics


def test_descriptive_statistics() -> None:
    """Assert DescriptiveStatistics calculates expected values on known vector."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    desc = DescriptiveStatistics()
    summary = desc.compute_summary(data)

    assert summary.count == 10
    assert summary.mean == 5.5
    assert summary.median == 5.5
    assert summary.min_val == 1.0
    assert summary.max_val == 10.0
    assert summary.q25 == 3.25
    assert summary.q75 == 7.75
    assert summary.iqr == 4.5


def test_normality_checker_normal_and_non_normal() -> None:
    """Assert NormalityChecker correctly identifies normal vs non-normal distributions."""
    rng = np.random.default_rng(42)
    normal_data = rng.normal(loc=100.0, scale=15.0, size=500)
    exp_data = rng.exponential(scale=2.0, size=500)

    checker = NormalityChecker()

    res_norm = checker.check_normality(normal_data)
    assert res_norm.is_normal is True
    assert res_norm.recommended_path == "parametric"

    res_exp = checker.check_normality(exp_data)
    assert res_exp.is_normal is False
    assert res_exp.recommended_path == "non-parametric"


def test_homogeneity_checker() -> None:
    """Assert HomogeneityChecker detects equal vs unequal variances."""
    rng = np.random.default_rng(42)
    sample_a = rng.normal(loc=0.0, scale=1.0, size=200)
    sample_b = rng.normal(loc=0.0, scale=1.0, size=200)
    sample_c_hetero = rng.normal(loc=0.0, scale=5.0, size=200)

    checker = HomogeneityChecker()

    res_homo = checker.check_homogeneity(sample_a, sample_b)
    assert res_homo.is_homoscedastic is True

    res_hetero = checker.check_homogeneity(sample_a, sample_c_hetero)
    assert res_hetero.is_homoscedastic is False


def test_correlation_selector() -> None:
    """Assert CorrelationSelector automatically picks Pearson for normal data and Spearman for non-normal."""
    rng = np.random.default_rng(42)
    
    # Bivariate normal pair
    x_norm = rng.normal(loc=10, scale=2, size=300)
    y_norm = x_norm * 2.5 + rng.normal(loc=0, scale=1, size=300)

    # Non-normal pair
    x_exp = rng.exponential(scale=1.5, size=300)
    y_exp = x_exp**2 + rng.exponential(scale=1.0, size=300)

    selector = CorrelationSelector()

    res_pearson = selector.compute_correlation(x_norm, y_norm)
    assert res_pearson.method == "Pearson"
    assert res_pearson.is_statistically_significant is True

    res_spearman = selector.compute_correlation(x_exp, y_exp)
    assert res_spearman.method == "Spearman Rank"
    assert res_spearman.is_statistically_significant is True
