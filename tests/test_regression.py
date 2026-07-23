"""Unit tests for OLS, Multiple Linear, and Binary Logistic regression engines."""

import numpy as np
import polars as pl
import pytest
from statistics.regression.logistic import LogisticRegressionEngine
from statistics.regression.multiple import MultipleRegressionEngine
from statistics.regression.ols import OLSRegressionEngine


def test_ols_regression_engine() -> None:
    """Validate OLS regression parameter recovery and diagnostics on linear data."""
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, 100)
    # True relationship: y = 3.5 * x + 10.0 + N(0, 0.5)
    y = 3.5 * x + 10.0 + rng.normal(0, 0.5, size=100)

    engine = OLSRegressionEngine()
    result = engine.fit(y, x, feature_names=["x"])

    assert result.coefficients["intercept"] == pytest.approx(10.0, abs=0.5)
    assert result.coefficients["x"] == pytest.approx(3.5, abs=0.2)
    assert result.diagnostics.r_squared > 0.95
    assert result.diagnostics.durbin_watson == pytest.approx(2.0, abs=0.5)
    assert len(result.residuals) == 100


def test_multiple_regression_and_vif() -> None:
    """Validate multiple regression and VIF multicollinearity detection."""
    rng = np.random.default_rng(42)
    n = 150
    x1 = rng.uniform(0, 50, size=n)
    x2_collinear = x1 * 2.0 + rng.normal(0, 0.01, size=n)  # Extremely collinear
    x3_independent = rng.uniform(10, 100, size=n)

    y = 2.0 * x1 + 0.5 * x3_independent + rng.normal(0, 1.0, size=n)

    df_X = pl.DataFrame({"x1": x1, "x2_collinear": x2_collinear, "x3": x3_independent})

    engine = MultipleRegressionEngine()
    result = engine.fit(y, df_X)

    vif_report = result.multicollinearity
    assert vif_report.has_high_multicollinearity is True
    assert "x1" in vif_report.multicollinear_features or "x2_collinear" in vif_report.multicollinear_features


def test_logistic_regression_engine() -> None:
    """Validate Binary Logistic Regression optimization, odds ratios, and accuracy."""
    rng = np.random.default_rng(42)
    n = 300
    x = rng.normal(0, 2, size=n)
    # Logit = 1.5 * x - 0.5
    prob = 1.0 / (1.0 + np.exp(-(1.5 * x - 0.5)))
    y = (rng.uniform(0, 1, size=n) < prob).astype(int)

    engine = LogisticRegressionEngine()
    result = engine.fit(y, x, feature_names=["x"])

    assert result.coefficients["x"] > 0.0
    assert result.odds_ratios["x"] > 1.0
    assert result.accuracy > 0.75
    assert result.mcfadden_pseudo_r2 > 0.15
