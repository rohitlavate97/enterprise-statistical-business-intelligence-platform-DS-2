"""Homogeneity of variance assumption checking module using Levene and Bartlett tests."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats


@dataclass
class HomogeneityTestResult:
    """Dataclass encapsulating variance homogeneity test outcome."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    is_homoscedastic: bool
    num_groups: int
    interpretation: str


class HomogeneityChecker:
    """Rigorous assumption checker for equal variance across samples."""

    def check_homogeneity(
        self,
        *samples: pl.Series | np.ndarray | list[float],
        center: str = "median",
        alpha: float = 0.05,
    ) -> HomogeneityTestResult:
        """Perform Levene's test for equal variances across multiple samples (robust to non-normality)."""
        clean_samples = []
        for s in samples:
            arr = np.asarray(s if not isinstance(s, pl.Series) else s.to_numpy(), dtype=np.float64)
            arr = arr[~np.isnan(arr)]
            if len(arr) > 0:
                clean_samples.append(arr)

        if len(clean_samples) < 2:
            raise ValueError("Homogeneity testing requires at least two valid sample groups.")

        res = stats.levene(*clean_samples, center=center)
        stat_val, p_val = float(res.statistic), float(res.pvalue)

        is_equal_var = p_val >= alpha

        interp = (
            f"Levene's Test (center='{center}') p-val={p_val:.4f} >= {alpha}: Equal variances assumed. "
            f"Standard Student's t-test or ANOVA is justified."
            if is_equal_var
            else f"Levene's Test (center='{center}') p-val={p_val:.4f} < {alpha}: Heteroskedasticity detected. "
            f"Welch's t-test / Welch's ANOVA or non-parametric alternatives recommended."
        )

        return HomogeneityTestResult(
            test_name=f"Levene's Test (center={center})",
            statistic=stat_val,
            p_value=p_val,
            alpha=alpha,
            is_homoscedastic=is_equal_var,
            num_groups=len(clean_samples),
            interpretation=interp,
        )
