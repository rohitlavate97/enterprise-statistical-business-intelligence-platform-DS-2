"""Multiple hypothesis testing correction utilities (Bonferroni and Benjamini-Hochberg FDR)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
from statsmodels.stats.multitest import multipletests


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
        if len(raw_p) == 0:
            raise ValueError("Multiple comparison correction requires at least one p-value.")

        method_key = "fdr_bh" if method.lower() in ("benjamini-hochberg", "bh", "fdr_bh") else "bonferroni"
        method_name = "Benjamini-Hochberg FDR" if method_key == "fdr_bh" else "Bonferroni FWER"

        reject, p_adj, _, _ = multipletests(raw_p, alpha=alpha, method=method_key)

        return MultipleComparisonResult(
            method=method_name,
            raw_p_values=raw_p.tolist(),
            adjusted_p_values=p_adj.tolist(),
            alpha=alpha,
            significant_flags=reject.tolist(),
            num_tests=len(raw_p),
            num_significant_raw=int(np.sum(raw_p < alpha)),
            num_significant_adjusted=int(np.sum(reject)),
        )
