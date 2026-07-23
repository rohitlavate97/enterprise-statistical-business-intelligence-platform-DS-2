"""Multiple hypothesis testing correction utilities (Bonferroni and Benjamini-Hochberg FDR)."""

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class MultipleComparisonResult:
    """Dataclass encapsulating adjusted p-values and decision status under familywise/FDR control."""

    method: str  # "bonferroni" vs "benjamini-hochberg"
    raw_p_values: list[float]
    adjusted_p_values: list[float]
    alpha: float
    significant_flags: list[bool]
    num_tests: int
    num_significant_raw: int
    num_significant_adjusted: int


class MultipleComparisonCorrector:
    """Adjusts p-values to control Family-Wise Error Rate (FWER) or False Discovery Rate (FDR)."""

    def adjust_p_values(
        self,
        p_values: list[float] | np.ndarray,
        method: str = "benjamini-hochberg",
        alpha: float = 0.05,
    ) -> MultipleComparisonResult:
        """Apply Bonferroni (FWER) or Benjamini-Hochberg (FDR) adjustment to a vector of p-values."""
        raw_p = np.asarray(p_values, dtype=np.float64)
        n = len(raw_p)
        if n == 0:
            raise ValueError("Multiple comparison correction requires at least one p-value.")

        method_lower = method.lower()
        if method_lower in ("bonferroni", "fwer"):
            method_name = "Bonferroni FWER"
            p_adj = np.minimum(1.0, raw_p * n)
        else:
            method_name = "Benjamini-Hochberg FDR"
            # Sort order indices
            sort_idx = np.argsort(raw_p)
            rev_idx = np.argsort(sort_idx)
            sorted_p = raw_p[sort_idx]
            
            # Step-up FDR correction formula: p_adj[i] = p_sorted[i] * N / (i + 1)
            ranks = np.arange(1, n + 1)
            adjusted_sorted = sorted_p * n / ranks
            
            # Monotonicity adjustment from highest to lowest rank
            adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
            p_adj = np.minimum(1.0, adjusted_sorted[rev_idx])

        significant = p_adj < alpha

        return MultipleComparisonResult(
            method=method_name,
            raw_p_values=raw_p.tolist(),
            adjusted_p_values=p_adj.tolist(),
            alpha=alpha,
            significant_flags=significant.tolist(),
            num_tests=n,
            num_significant_raw=int(np.sum(raw_p < alpha)),
            num_significant_adjusted=int(np.sum(significant)),
        )
