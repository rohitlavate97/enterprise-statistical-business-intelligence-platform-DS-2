"""Time series decomposition module (Trend, Seasonality, and Residual components)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from statsmodels.tsa.seasonal import seasonal_decompose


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
    """Decomposes time series data into trend, seasonal, and residual noise components."""

    def decompose(
        self,
        data: pl.Series | np.ndarray | list[float],
        dates: list[str] | None = None,
        period: int = 7,
        model: str = "additive",
    ) -> DecompositionResult:
        """Perform classical time series decomposition."""
        arr = np.asarray(data if not isinstance(data, pl.Series) else data.to_numpy(), dtype=np.float64)
        n = len(arr)

        if n < 2 * period:
            raise ValueError(f"Decomposition requires at least 2 full periods of observations; got N={n}, period={period}.")

        # Classical seasonal decomposition
        res = seasonal_decompose(arr, model=model, period=period, extrapolate_trend="freq")

        trend_list = np.nan_to_num(res.trend, nan=float(np.nanmean(res.trend))).tolist()
        seasonal_list = np.nan_to_num(res.seasonal, nan=0.0).tolist()
        resid_list = np.nan_to_num(res.resid, nan=0.0).tolist()

        date_list = dates or [f"T+{i}" for i in range(n)]

        return DecompositionResult(
            dates=date_list,
            observed=arr.tolist(),
            trend=trend_list,
            seasonal=seasonal_list,
            residual=resid_list,
            model_type=model,
            period=period,
        )
