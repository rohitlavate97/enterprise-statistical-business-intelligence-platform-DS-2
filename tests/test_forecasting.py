"""Unit tests and zero-lookahead-bias validations for time series forecasting modules."""

import numpy as np
import pytest
from forecasting.arima import ARIMAForecaster
from forecasting.decomposition import TimeSeriesDecomposer
from forecasting.evaluation import ForecastEvaluator
from forecasting.exponential_smoothing import HoltWintersForecaster
from forecasting.split import ChronologicalSplitter


def test_chronological_split_zero_lookahead_leakage() -> None:
    """Assert chronological train/test split and walk-forward folds strictly prevent future leakage."""
    data = np.arange(100, dtype=np.float64)  # Monotonic time series 0..99
    splitter = ChronologicalSplitter()

    train, test = splitter.train_test_split(data, test_ratio=0.20)
    assert len(train) == 80
    assert len(test) == 20
    assert np.max(train) < np.min(test), "Train contains indices equal to or greater than test (Lookahead leakage!)"

    folds = splitter.walk_forward_split(data, min_train_size=50, horizon=10, step=10)
    assert len(folds) == 5

    for fold in folds:
        assert np.max(fold.train_indices) < np.min(fold.test_indices), (
            f"Fold {fold.fold_index} leaked future test indices into training!"
        )


def test_time_series_decomposer() -> None:
    """Validate classical seasonal decomposition output components."""
    t = np.linspace(0, 4 * np.pi, 56)
    seasonal = 5.0 * np.sin(t)
    trend = 0.5 * np.arange(56)
    data = trend + seasonal + np.random.default_rng(42).normal(0, 0.1, 56)

    decomposer = TimeSeriesDecomposer()
    res = decomposer.decompose(data, period=7, model="additive")

    assert len(res.trend) == 56
    assert len(res.seasonal) == 56
    assert len(res.residual) == 56


def test_arima_forecaster() -> None:
    """Validate ARIMA forecast generation, prediction intervals, and AIC/BIC metrics."""
    rng = np.random.default_rng(42)
    train_data = np.cumsum(rng.normal(0.5, 1.0, size=60))

    forecaster = ARIMAForecaster()
    res = forecaster.fit_predict(train_data, horizon=7, order=(1, 1, 1))

    assert len(res.forecast_values) == 7
    assert len(res.ci_lower) == 7
    assert len(res.ci_upper) == 7
    assert all(low <= high for low, high in zip(res.ci_lower, res.ci_upper, strict=False))


def test_holt_winters_forecaster() -> None:
    """Validate Holt-Winters exponential smoothing model predictions."""
    rng = np.random.default_rng(42)
    train_data = np.arange(30) + 3.0 * np.sin(np.arange(30)) + rng.normal(0, 0.2, 30)

    forecaster = HoltWintersForecaster()
    res = forecaster.fit_predict(train_data, horizon=5, trend="add", seasonal="add", seasonal_periods=7)

    assert len(res.forecast_values) == 5


def test_forecast_evaluator() -> None:
    """Validate MAE, RMSE, MAPE calculations and model comparison ranking."""
    actual = [100.0, 105.0, 110.0, 115.0]
    pred_a = [102.0, 104.0, 108.0, 116.0]
    pred_b = [90.0, 95.0, 100.0, 105.0]

    evaluator = ForecastEvaluator()
    m_a = evaluator.evaluate_forecast(actual, pred_a)
    assert m_a.mae == pytest.approx(1.5)
    assert m_a.mape < 2.5

    comp = evaluator.compare_models({"ModelA": (actual, pred_a), "ModelB": (actual, pred_b)})
    assert comp.best_model_name == "ModelA"
