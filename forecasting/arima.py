"""ARIMA / SARIMA Time Series Forecasting Module."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class ARIMAForecastResult:
    """Dataclass encapsulating ARIMA forecast values, prediction intervals, and information criteria."""

    model_order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int] | None
    aic: float
    bic: float
    forecast_values: list[float]
    ci_lower: list[float]
    ci_upper: list[float]
    horizon: int
    interpretation: str


class ARIMAForecaster:
    """ARIMA and SARIMA forecasting engine with confidence/prediction interval bounds."""

    def fit_predict(
        self,
        train_data: pl.Series | np.ndarray | list[float],
        horizon: int = 7,
        order: tuple[int, int, int] = (1, 1, 1),
        seasonal_order: tuple[int, int, int, int] | None = None,
        alpha: float = 0.05,
    ) -> ARIMAForecastResult:
        """Fit (S)ARIMA model on chronological training data and generate out-of-sample forecast."""
        arr_train = np.asarray(
            train_data if not isinstance(train_data, pl.Series) else train_data.to_numpy(),
            dtype=np.float64,
        )

        if len(arr_train) < 10:
            raise ValueError(f"ARIMA model fitting requires at least 10 training observations; got {len(arr_train)}.")

        # Fit Statsmodels ARIMA / SARIMA model
        model = ARIMA(arr_train, order=order, seasonal_order=seasonal_order)
        fitted_model = model.fit()

        aic_val = float(fitted_model.aic)
        bic_val = float(fitted_model.bic)

        # Out-of-sample forecast with confidence interval bounds
        forecast_res = fitted_model.get_forecast(steps=horizon)
        forecast_mean = forecast_res.predicted_mean.tolist()

        conf_int = forecast_res.conf_int(alpha=alpha)
        ci_low = conf_int[:, 0].tolist()
        ci_high = conf_int[:, 1].tolist()

        s_order_str = f" x {seasonal_order}" if seasonal_order else ""
        interp = (
            f"ARIMA{order}{s_order_str} fit (AIC={aic_val:.2f}, BIC={bic_val:.2f}). "
            f"Generated {horizon}-step out-of-sample forecast with {(1.0-alpha):.0%} prediction intervals."
        )

        return ARIMAForecastResult(
            model_order=order,
            seasonal_order=seasonal_order,
            aic=aic_val,
            bic=bic_val,
            forecast_values=forecast_mean,
            ci_lower=ci_low,
            ci_upper=ci_high,
            horizon=horizon,
            interpretation=interp,
        )
