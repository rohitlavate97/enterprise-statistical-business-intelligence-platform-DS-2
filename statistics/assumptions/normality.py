"""Normality assumption checking module enforcing Shapiro-Wilk and D'Agostino-Pearson tests."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats


@dataclass
class NormalityTestResult:
    """Dataclass encapsulating normality test outcome and recommended statistical downstream path."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    is_normal: bool
    sample_size: int
    recommended_path: str  # "parametric" vs "non-parametric"
    interpretation: str


class NormalityChecker:
    """Rigorous assumption checker for normality prior to selecting hypothesis tests."""

    def check_normality(
        self,
        data: pl.Series | np.ndarray | list[float],
        alpha: float = 0.05,
    ) -> NormalityTestResult:
        """Evaluate normality assumption using Shapiro-Wilk (N <= 5000) or D'Agostino-Pearson (N > 5000)."""
        arr = np.asarray(data if not isinstance(data, pl.Series) else data.to_numpy(), dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        n = len(arr)

        if n < 3:
            raise ValueError(f"Normality tests require at least 3 valid observations; got N={n}.")

        if n <= 5000:
            test_name = "Shapiro-Wilk Test"
            res = stats.shapiro(arr)
            stat_val, p_val = float(res.statistic), float(res.pvalue)
        else:
            test_name = "D'Agostino-Pearson K2 Test"
            res = stats.normaltest(arr)
            stat_val, p_val = float(res.statistic), float(res.pvalue)

        is_normal = p_val >= alpha
        path = "parametric" if is_normal else "non-parametric"

        interp = (
            f"{test_name} p-value={p_val:.4e} >= {alpha}: Failed to reject null hypothesis of normality. "
            f"Parametric tests (e.g., Student's t-test, ANOVA) are justified."
            if is_normal
            else f"{test_name} p-value={p_val:.4e} < {alpha}: Rejected null hypothesis of normality. "
            f"Non-parametric tests (e.g., Mann-Whitney U, Kruskal-Wallis) recommended."
        )

        return NormalityTestResult(
            test_name=test_name,
            statistic=stat_val,
            p_value=p_val,
            alpha=alpha,
            is_normal=is_normal,
            sample_size=n,
            recommended_path=path,
            interpretation=interp,
        )
