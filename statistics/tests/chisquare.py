"""Chi-Square test of independence module with expected-frequency assumption checks."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats


@dataclass
class ChiSquareTestResult:
    """Dataclass encapsulating Chi-Square test metrics, expected frequencies, and Cramér's V."""

    test_name: str
    chi2_statistic: float
    p_value: float
    degrees_of_freedom: int
    cramers_v: float
    has_low_expected_frequencies: bool
    min_expected_frequency: float
    is_rejected: bool
    interpretation: str


class ChiSquareEngine:
    """Chi-Square test of independence engine enforcing expected count >= 5 validation."""

    def test_independence(
        self,
        contingency_matrix: np.ndarray | list[list[int]],
        alpha: float = 0.05,
    ) -> ChiSquareTestResult:
        """Perform Chi-Square test of independence on a 2D contingency matrix."""
        matrix = np.asarray(contingency_matrix, dtype=np.float64)

        if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
            raise ValueError("Chi-Square test requires a 2D contingency table of at least 2x2 dimensions.")

        res = stats.chi2_contingency(matrix)
        chi2_stat = float(res.statistic)
        p_val = float(res.pvalue)
        dof = int(res.dof)
        expected = res.expected_freq

        min_exp = float(np.min(expected))
        has_low_exp = min_exp < 5.0

        # Cramér's V effect size: sqrt(chi2 / (n * min(r-1, c-1)))
        n_total = float(np.sum(matrix))
        min_dim = min(matrix.shape[0] - 1, matrix.shape[1] - 1)
        cramers_v = float(np.sqrt(chi2_stat / (n_total * min_dim))) if (n_total > 0 and min_dim > 0) else 0.0

        is_rejected = p_val < alpha

        warnings = []
        if has_low_exp:
            warnings.append(
                f"WARNING: Expected frequency check violated! Minimum expected cell count = {min_exp:.2f} < 5. "
                f"Fisher's Exact Test or cell pooling is recommended."
            )

        interp = (
            f"Chi-Square Test (chi2={chi2_stat:.4f}, dof={dof}, p-val={p_val:.4e}) < {alpha}: "
            f"Statistically significant association. Cramér's V = {cramers_v:.4f}. " + " ".join(warnings)
            if is_rejected
            else f"Chi-Square Test (chi2={chi2_stat:.4f}, dof={dof}, p-val={p_val:.4e}) >= {alpha}: "
            f"No statistically significant association between categorical variables. " + " ".join(warnings)
        )

        return ChiSquareTestResult(
            test_name="Chi-Square Test of Independence",
            chi2_statistic=chi2_stat,
            p_value=p_val,
            degrees_of_freedom=dof,
            cramers_v=cramers_v,
            has_low_expected_frequencies=has_low_exp,
            min_expected_frequency=min_exp,
            is_rejected=is_rejected,
            interpretation=interp,
        )
