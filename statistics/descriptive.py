"""Descriptive statistics module using SciPy and Polars for central tendency, dispersion, and moments."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats


@dataclass
class SummaryStatistics:
    """Dataclass encapsulating comprehensive descriptive summary metrics."""

    count: int
    mean: float
    std_dev: float
    variance: float
    median: float
    iqr: float
    mad: float
    skewness: float
    kurtosis: float
    min_val: float
    max_val: float
    q25: float
    q75: float


class DescriptiveStatistics:
    """Calculates statistically sound central tendency, dispersion, and distributional shape metrics."""

    def compute_summary(self, data: pl.Series | np.ndarray | list[float]) -> SummaryStatistics:
        """Compute full descriptive statistical summary on numerical series."""
        arr = np.asarray(data if not isinstance(data, pl.Series) else data.to_numpy(), dtype=np.float64)
        arr = arr[~np.isnan(arr)]

        if len(arr) == 0:
            raise ValueError("Input array must contain at least one non-null numeric observation.")

        count = len(arr)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if count > 1 else 0.0
        var_val = float(np.var(arr, ddof=1)) if count > 1 else 0.0
        med_val = float(np.median(arr))

        q25 = float(np.percentile(arr, 25))
        q75 = float(np.percentile(arr, 75))
        iqr_val = q75 - q25

        # Median Absolute Deviation (MAD)
        mad_val = float(np.median(np.abs(arr - med_val)))

        # Higher moments (Fisher's definition: normal kurtosis = 0.0)
        skew_val = float(stats.skew(arr)) if count > 2 else 0.0
        kurt_val = float(stats.kurtosis(arr)) if count > 3 else 0.0

        return SummaryStatistics(
            count=count,
            mean=mean_val,
            std_dev=std_val,
            variance=var_val,
            median=med_val,
            iqr=iqr_val,
            mad=mad_val,
            skewness=skew_val,
            kurtosis=kurt_val,
            min_val=float(np.min(arr)),
            max_val=float(np.max(arr)),
            q25=q25,
            q75=q75,
        )
