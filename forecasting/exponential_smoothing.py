"""Exponential Smoothing / Holt-Winters Time Series Forecasting Module."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass
class ExponentialSmoothingResult:
    """Dataclass encapsulating Exponential Smoothing forecast values and model parameters."""

    trend_type: str | None
    seasonal_type: str | None
    seasonal_periods: int | None
    aic: float
    bic: float
    forecast_values: list[float]
    horizon: int
    interpretation: str


class HoltWintersForecaster:
    """Holt-Winters Exponential Smoothing forecasting engine."""

    def fit_predict(
        self,
        train_data: pl.Series | np.ndarray | list[float],
        horizon: int = 7,
        trend: str | None = "add",
        seasonal: str | None = "add",
        seasonal_periods: int | None = 7,
    ) -> ExponentialSmoothingResult:
        """Fit Holt-Winters Exponential Smoothing model and generate predictions."""
        arr_train = np.asarray(
            train_data if not isinstance(train_data, pl.Series) else train_data.to_numpy(),
            dtype=np.float64,
        )

        if len(arr_train) < (2 * (seasonal_periods or 7)):
            raise ValueError(f"Holt-Winters requires at least 2 full seasonal periods of training data.")

        model = ExponentialSmoothing(
            arr_train,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        fitted_model = model.fit()

        forecast_vals = fitted_model.forecast(steps=horizon).tolist()

        aic_val = float(getattr(fitted_model, "aic", 0.0))
        bic_val = float(getattr(fitted_model, "bic", 0.0))

        interp = (
            f"Holt-Winters (trend={trend}, seasonal={seasonal}, period={seasonal_periods}) "
            f"AIC={aic_val:.2f}, BIC={bic_val:.2f}. Generated {horizon}-step forecast."
        )

        return ExponentialSmoothingResult(
            trend_type=trend,
            seasonal_type=seasonal,
            seasonal_periods=seasonal_periods,
            aic=aic_val,
            bic=bic_val,
            forecast_values=forecast_vals,
            horizon=horizon,
            interpretation=interp,
        )
