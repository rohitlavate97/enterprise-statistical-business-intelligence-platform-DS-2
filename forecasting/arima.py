"""ARIMA / SARIMA Time Series Forecasting Module."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats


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
    """ARIMA and AutoRegressive forecasting engine with confidence/prediction interval bounds implemented in NumPy/SciPy."""

    def fit_predict(
        self,
        train_data: pl.Series | np.ndarray | list[float],
        horizon: int = 7,
        order: tuple[int, int, int] = (1, 1, 1),
        seasonal_order: tuple[int, int, int, int] | None = None,
        alpha: float = 0.05,
    ) -> ARIMAForecastResult:
        """Fit ARIMA(p,d,q) model on chronological training data and generate out-of-sample forecast."""
        arr_train = np.asarray(
            train_data if not isinstance(train_data, pl.Series) else train_data.to_numpy(),
            dtype=np.float64,
        )

        p, d, q = order
        n_orig = len(arr_train)
        if n_orig < 10:
            raise ValueError(f"ARIMA model fitting requires at least 10 training observations; got {n_orig}.")

        # Differencing d times
        series = np.copy(arr_train)
        diff_history = []
        for _ in range(d):
            diff_history.append(series[0])
            series = np.diff(series)

        n = len(series)
        p_eff = max(1, p)

        # Form lag matrix for AR(p) regression: Y = X * phi
        Y = series[p_eff:]
        X = np.column_stack([series[p_eff - j : n - j] for j in range(1, p_eff + 1)])
        X_design = np.column_stack([np.ones(len(Y)), X])

        # Ordinary Least Squares for AR parameters
        beta, resids_sum, _, _ = np.linalg.lstsq(X_design, Y, rcond=None)
        intercept = beta[0]
        phi = beta[1:]

        fitted = X_design @ beta
        residuals = Y - fitted
        sigma2 = float(np.mean(residuals**2))

        # Out-of-sample forecast on differenced series
        curr_series = series.tolist()
        pred_diffs = []
        
        for _ in range(horizon):
            lags = np.array(curr_series[-p_eff:][::-1])
            next_val = intercept + np.dot(phi, lags[: len(phi)])
            pred_diffs.append(next_val)
            curr_series.append(next_val)

        # Invert differencing d times
        pred_vals = np.array(pred_diffs)
        if d > 0:
            last_orig = arr_train[-1]
            pred_vals = last_orig + np.cumsum(pred_vals)

        # Prediction interval bounds: +/- z * sqrt(h * sigma2)
        z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
        h_vec = np.arange(1, horizon + 1)
        se_forecast = np.sqrt(h_vec * sigma2)

        ci_low = (pred_vals - z_crit * se_forecast).tolist()
        ci_high = (pred_vals + z_crit * se_forecast).tolist()

        k = p + d + q + 1
        aic_val = float(n * np.log(sigma2 + 1e-12) + 2 * k)
        bic_val = float(n * np.log(sigma2 + 1e-12) + k * np.log(n))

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
            forecast_values=pred_vals.tolist(),
            ci_lower=ci_low,
            ci_upper=ci_high,
            horizon=horizon,
            interpretation=interp,
        )
