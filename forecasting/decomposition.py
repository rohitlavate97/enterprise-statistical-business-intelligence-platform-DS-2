"""Time series decomposition module (Trend, Seasonality, and Residual components)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


@dataclass
class DecompositionResult:
    """Dataclass encapsulating trend, seasonal, and residual time series components."""

    dates: list[str]
    observed: list[float]
    trend: list[float]
    seasonal: list[float]
    residual: list[float]
    model_type: str  # "additive" vs "multiplicative"
    period: int


class TimeSeriesDecomposer:
    """Decomposes time series data into trend, seasonal, and residual noise components using pure NumPy."""

    def decompose(
        self,
        data: pl.Series | np.ndarray | list[float],
        dates: list[str] | None = None,
        period: int = 7,
        model: str = "additive",
    ) -> DecompositionResult:
        """Perform classical time series decomposition using centered moving average smoothing."""
        arr = np.asarray(data if not isinstance(data, pl.Series) else data.to_numpy(), dtype=np.float64)
        n = len(arr)

        if n < 2 * period:
            raise ValueError(f"Decomposition requires at least 2 full periods of observations; got N={n}, period={period}.")

        # Centered moving average for trend estimation
        kernel = np.ones(period) / float(period)
        trend = np.convolve(arr, kernel, mode="same")
        # Fix boundary endpoints
        half = period // 2
        trend[:half] = np.mean(arr[:period])
        trend[-half:] = np.mean(arr[-period:])

        detrended = arr - trend if model == "additive" else arr / (trend + 1e-12)

        # Average seasonal component per seasonal index
        seasonal_pattern = np.zeros(period)
        for i in range(period):
            seasonal_pattern[i] = np.mean(detrended[i::period])

        # Center seasonal pattern so its sum is 0 (additive) or mean is 1 (multiplicative)
        if model == "additive":
            seasonal_pattern -= np.mean(seasonal_pattern)
            seasonal = np.tile(seasonal_pattern, int(np.ceil(n / period)))[:n]
            residual = arr - trend - seasonal
        else:
            seasonal_pattern /= (np.mean(seasonal_pattern) + 1e-12)
            seasonal = np.tile(seasonal_pattern, int(np.ceil(n / period)))[:n]
            residual = arr / ((trend * seasonal) + 1e-12)

        date_list = dates or [f"T+{i}" for i in range(n)]

        return DecompositionResult(
            dates=date_list,
            observed=arr.tolist(),
            trend=trend.tolist(),
            seasonal=seasonal.tolist(),
            residual=residual.tolist(),
            model_type=model,
            period=period,
        )
