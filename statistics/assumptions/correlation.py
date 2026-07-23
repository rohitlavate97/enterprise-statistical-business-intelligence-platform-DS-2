"""Correlation selector module choosing Pearson vs Spearman based on normality assumptions."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats
from statistics.assumptions.normality import NormalityChecker


@dataclass
class CorrelationResult:
    """Dataclass encapsulating selected correlation coefficient and p-value."""

    method: str  # "Pearson" vs "Spearman"
    correlation_coefficient: float
    p_value: float
    alpha: float
    is_statistically_significant: bool
    interpretation: str


class CorrelationSelector:
    """Selects and computes Pearson vs Spearman correlation based on empirical normality checks."""

    def __init__(self) -> None:
        self.normality_checker = NormalityChecker()

    def compute_correlation(
        self,
        x: pl.Series | np.ndarray | list[float],
        y: pl.Series | np.ndarray | list[float],
        alpha: float = 0.05,
    ) -> CorrelationResult:
        """Automated statistical decision tree selecting Pearson (if bivariate normal) or Spearman (if non-normal)."""
        arr_x = np.asarray(x if not isinstance(x, pl.Series) else x.to_numpy(), dtype=np.float64)
        arr_y = np.asarray(y if not isinstance(y, pl.Series) else y.to_numpy(), dtype=np.float64)

        mask = ~(np.isnan(arr_x) | np.isnan(arr_y))
        clean_x = arr_x[mask]
        clean_y = arr_y[mask]

        if len(clean_x) < 3:
            raise ValueError("Correlation calculations require at least 3 paired observations.")

        norm_x = self.normality_checker.check_normality(clean_x, alpha=alpha)
        norm_y = self.normality_checker.check_normality(clean_y, alpha=alpha)

        # If both series are normal, use Pearson; otherwise fall back to non-parametric Spearman
        if norm_x.is_normal and norm_y.is_normal:
            method = "Pearson"
            res = stats.pearsonr(clean_x, clean_y)
            coef, p_val = float(res.statistic), float(res.pvalue)
        else:
            method = "Spearman Rank"
            res = stats.spearmanr(clean_x, clean_y)
            coef, p_val = float(res.statistic), float(res.pvalue)

        is_sig = p_val < alpha
        interp = (
            f"{method} correlation coefficient r={coef:.4f} (p-value={p_val:.4e}). "
            f"{'Statistically significant association.' if is_sig else 'No statistically significant linear/monotonic association.'} "
            f"Note: Correlation does not imply causation."
        )

        return CorrelationResult(
            method=method,
            correlation_coefficient=coef,
            p_value=p_val,
            alpha=alpha,
            is_statistically_significant=is_sig,
            interpretation=interp,
        )
