"""Exponential Smoothing / Holt-Winters Time Series Forecasting Module."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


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
    """Holt-Winters Exponential Smoothing forecasting engine implemented in pure NumPy."""

    def fit_predict(
        self,
        train_data: pl.Series | np.ndarray | list[float],
        horizon: int = 7,
        trend: str | None = "add",
        seasonal: str | None = "add",
        seasonal_periods: int | None = 7,
        alpha: float = 0.2,
        beta: float = 0.1,
        gamma: float = 0.1,
    ) -> ExponentialSmoothingResult:
        """Fit Holt-Winters Exponential Smoothing model and generate predictions."""
        arr_train = np.asarray(
            train_data if not isinstance(train_data, pl.Series) else train_data.to_numpy(),
            dtype=np.float64,
        )

        p = seasonal_periods or 7
        n = len(arr_train)
        if n < 2 * p:
            raise ValueError(f"Holt-Winters requires at least 2 full seasonal periods of training data.")

        # Initialize level, trend, and seasonal indices
        level = float(np.mean(arr_train[:p]))
        trend_val = float((np.mean(arr_train[p:2*p]) - np.mean(arr_train[:p])) / p)
        seasonals = (arr_train[:p] - level).tolist()

        levels = [level]
        trends = [trend_val]
        forecast_in_sample = []

        for i in range(n):
            val = arr_train[i]
            s_idx = i % p
            prev_level = levels[-1]
            prev_trend = trends[-1]
            prev_s = seasonals[s_idx]

            # Forecast step
            pred = prev_level + prev_trend + prev_s
            forecast_in_sample.append(pred)

            # Update level, trend, seasonal
            new_level = alpha * (val - prev_s) + (1.0 - alpha) * (prev_level + prev_trend)
            new_trend = beta * (new_level - prev_level) + (1.0 - beta) * prev_trend
            new_s = gamma * (val - new_level) + (1.0 - gamma) * prev_s

            levels.append(new_level)
            trends.append(new_trend)
            seasonals[s_idx] = new_s

        # Out of sample forecast
        final_level = levels[-1]
        final_trend = trends[-1]
        forecast_out = []

        for h in range(1, horizon + 1):
            s_idx = (n + h - 1) % p
            pred_h = final_level + h * final_trend + seasonals[s_idx]
            forecast_out.append(float(pred_h))

        # Sum of squared errors for AIC/BIC
        sse = float(np.sum((arr_train - np.array(forecast_in_sample)) ** 2))
        k = 3 + p  # level, trend, gamma + p seasonal components
        aic_val = n * np.log(sse / n) + 2 * k if sse > 0 else 0.0
        bic_val = n * np.log(sse / n) + k * np.log(n) if sse > 0 else 0.0

        interp = (
            f"Holt-Winters (trend={trend}, seasonal={seasonal}, period={p}) "
            f"AIC={aic_val:.2f}, BIC={bic_val:.2f}. Generated {horizon}-step forecast."
        )

        return ExponentialSmoothingResult(
            trend_type=trend,
            seasonal_type=seasonal,
            seasonal_periods=p,
            aic=float(aic_val),
            bic=float(bic_val),
            forecast_values=forecast_out,
            horizon=horizon,
            interpretation=interp,
        )
