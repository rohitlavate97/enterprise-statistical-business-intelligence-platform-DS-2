"""ANOVA module with assumption verification and Kruskal-Wallis non-parametric fallback."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats
from statistics.assumptions.homogeneity import HomogeneityChecker
from statistics.assumptions.normality import NormalityChecker


@dataclass
class ANOVATestResult:
    """Dataclass encapsulating ANOVA test outcome, group counts, and post-hoc comparisons."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    is_rejected: bool
    num_groups: int
    eta_squared: float  # Effect size
    assumptions_passed: bool
    interpretation: str
    post_hoc_summary: list[dict[str, Any]] | None


class ANOVAEngine:
    """Multi-group hypothesis testing engine (One-way ANOVA / Kruskal-Wallis)."""

    def __init__(self) -> None:
        self.normality_checker = NormalityChecker()
        self.homogeneity_checker = HomogeneityChecker()

    def compare_groups(
        self,
        groups: dict[str, pl.Series | np.ndarray | list[float]],
        alpha: float = 0.05,
    ) -> ANOVATestResult:
        """Compare means/medians across multiple named groups."""
        if len(groups) < 2:
            raise ValueError("ANOVA requires at least 2 sample groups.")

        clean_groups: dict[str, np.ndarray] = {}
        for g_name, g_data in groups.items():
            arr = np.asarray(g_data if not isinstance(g_data, pl.Series) else g_data.to_numpy(), dtype=np.float64)
            arr = arr[~np.isnan(arr)]
            if len(arr) >= 3:
                clean_groups[g_name] = arr

        if len(clean_groups) < 2:
            raise ValueError("ANOVA requires at least 2 groups with N >= 3 valid observations.")

        group_arrays = list(clean_groups.values())
        group_names = list(clean_groups.keys())

        # 1. Normality check per group
        all_normal = all(
            self.normality_checker.check_normality(arr, alpha=alpha).is_normal
            for arr in group_arrays
        )

        # 2. Homogeneity of variance check
        homo_res = self.homogeneity_checker.check_homogeneity(*group_arrays, alpha=alpha)
        equal_var = homo_res.is_homoscedastic

        post_hoc_res = None

        if all_normal and equal_var:
            test_name = "One-Way Parametric ANOVA"
            f_res = stats.f_oneway(*group_arrays)
            stat_val, p_val = float(f_res.statistic), float(f_res.pvalue)

            # Eta-squared effect size: SS_between / SS_total
            grand_mean = np.mean(np.concatenate(group_arrays))
            ss_between = sum(len(arr) * (np.mean(arr) - grand_mean) ** 2 for arr in group_arrays)
            ss_total = sum(np.sum((arr - grand_mean) ** 2) for arr in group_arrays)
            eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
            assumptions_passed = True

            # Post-hoc Tukey HSD if significant
            if p_val < alpha:
                tukey = stats.tukey_hsd(*group_arrays)
                post_hoc_res = []
                for i in range(len(group_names)):
                    for j in range(i + 1, len(group_names)):
                        post_hoc_res.append(
                            {
                                "group1": group_names[i],
                                "group2": group_names[j],
                                "p_value": float(tukey.pvalue[i, j]),
                                "is_significant": float(tukey.pvalue[i, j]) < alpha,
                            }
                        )
        else:
            test_name = "Kruskal-Wallis H-Test (Non-Parametric Fallback)"
            kw_res = stats.kruskal(*group_arrays)
            stat_val, p_val = float(kw_res.statistic), float(kw_res.pvalue)

            # H-statistic eta-squared approximation
            n_total = sum(len(arr) for arr in group_arrays)
            k = len(group_arrays)
            eta_sq = float((stat_val - k + 1) / (n_total - k)) if n_total > k else 0.0
            assumptions_passed = False

        is_rejected = p_val < alpha
        interp = (
            f"{test_name} p-value={p_val:.4e} < {alpha}: Statistically significant difference among groups. "
            f"Eta-squared = {eta_sq:.4f}."
            if is_rejected
            else f"{test_name} p-value={p_val:.4e} >= {alpha}: No statistically significant difference detected across groups."
        )

        return ANOVATestResult(
            test_name=test_name,
            statistic=stat_val,
            p_value=p_val,
            alpha=alpha,
            is_rejected=is_rejected,
            num_groups=len(clean_groups),
            eta_squared=eta_sq,
            assumptions_passed=assumptions_passed,
            interpretation=interp,
            post_hoc_summary=post_hoc_res,
        )
