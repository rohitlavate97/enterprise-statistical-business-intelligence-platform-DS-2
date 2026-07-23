"""Hypothesis testing module: Independent & Paired T-Tests with assumption-driven non-parametric fallbacks."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats
from statistics.assumptions.homogeneity import HomogeneityChecker
from statistics.assumptions.normality import NormalityChecker


@dataclass
class HypothesisTestResult:
    """Dataclass encapsulating hypothesis test results, assumption checks, and effect size."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    is_rejected: bool
    effect_size_name: str
    effect_size_val: float
    ci_lower: float | None
    ci_upper: float | None
    assumptions_passed: bool
    interpretation: str


class TwoSampleTestEngine:
    """Hypothesis testing engine for 2-sample comparisons enforcing assumption verification before test selection."""

    def __init__(self) -> None:
        self.normality_checker = NormalityChecker()
        self.homogeneity_checker = HomogeneityChecker()

    def compare_independent_samples(
        self,
        sample_a: pl.Series | np.ndarray | list[float],
        sample_b: pl.Series | np.ndarray | list[float],
        alpha: float = 0.05,
    ) -> HypothesisTestResult:
        """Compare two independent samples. Automatically selects Student's t, Welch's t, or Mann-Whitney U based on assumptions."""
        arr_a = np.asarray(sample_a if not isinstance(sample_a, pl.Series) else sample_a.to_numpy(), dtype=np.float64)
        arr_b = np.asarray(sample_b if not isinstance(sample_b, pl.Series) else sample_b.to_numpy(), dtype=np.float64)

        arr_a = arr_a[~np.isnan(arr_a)]
        arr_b = arr_b[~np.isnan(arr_b)]

        if len(arr_a) < 3 or len(arr_b) < 3:
            raise ValueError("Independent two-sample tests require at least 3 valid observations per group.")

        # 1. Assumption check: Normality
        norm_a = self.normality_checker.check_normality(arr_a, alpha=alpha)
        norm_b = self.normality_checker.check_normality(arr_b, alpha=alpha)
        both_normal = norm_a.is_normal and norm_b.is_normal

        # 2. Assumption check: Equal Variance
        homo_res = self.homogeneity_checker.check_homogeneity(arr_a, arr_b, alpha=alpha)
        equal_var = homo_res.is_homoscedastic

        # Decision Tree Execution
        if not both_normal:
            test_name = "Mann-Whitney U Test (Non-Parametric Fallback)"
            res = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
            stat_val, p_val = float(res.statistic), float(res.pvalue)

            # Rank-Biserial Correlation effect size for Mann-Whitney U
            u_stat = stat_val
            n_a, n_b = len(arr_a), len(arr_b)
            r_rb = 1.0 - (2.0 * u_stat) / (n_a * n_b)
            eff_name, eff_val = "Rank-Biserial Correlation", float(r_rb)
            ci_low, ci_high = None, None
            assumptions_passed = False

        elif not equal_var:
            test_name = "Welch's T-Test (Heteroskedasticity Robust)"
            res = stats.ttest_ind(arr_a, arr_b, equal_var=False)
            stat_val, p_val = float(res.statistic), float(res.pvalue)

            # Cohen's d (unequal variance variant)
            s_pooled = np.sqrt((np.var(arr_a, ddof=1) + np.var(arr_b, ddof=1)) / 2.0)
            d_val = (np.mean(arr_a) - np.mean(arr_b)) / s_pooled if s_pooled > 0 else 0.0
            eff_name, eff_val = "Cohen's d", float(d_val)

            # Confidence interval for difference in means
            cm = res.confidence_interval(confidence_level=1.0 - alpha)
            ci_low, ci_high = float(cm.low), float(cm.high)
            assumptions_passed = True

        else:
            test_name = "Student's Independent T-Test (Parametric)"
            res = stats.ttest_ind(arr_a, arr_b, equal_var=True)
            stat_val, p_val = float(res.statistic), float(res.pvalue)

            # Standard Cohen's d
            n_a, n_b = len(arr_a), len(arr_b)
            s_pooled = np.sqrt(
                ((n_a - 1) * np.var(arr_a, ddof=1) + (n_b - 1) * np.var(arr_b, ddof=1)) / (n_a + n_b - 2)
            )
            d_val = (np.mean(arr_a) - np.mean(arr_b)) / s_pooled if s_pooled > 0 else 0.0
            eff_name, eff_val = "Cohen's d", float(d_val)

            cm = res.confidence_interval(confidence_level=1.0 - alpha)
            ci_low, ci_high = float(cm.low), float(cm.high)
            assumptions_passed = True

        is_rejected = p_val < alpha
        interp = (
            f"{test_name} p-value={p_val:.4e} < {alpha}: Statistically significant difference between groups. "
            f"Effect size ({eff_name}) = {eff_val:.4f}."
            if is_rejected
            else f"{test_name} p-value={p_val:.4e} >= {alpha}: Failed to reject null hypothesis of equal means/medians."
        )

        return HypothesisTestResult(
            test_name=test_name,
            statistic=stat_val,
            p_value=p_val,
            alpha=alpha,
            is_rejected=is_rejected,
            effect_size_name=eff_name,
            effect_size_val=eff_val,
            ci_lower=ci_low,
            ci_upper=ci_high,
            assumptions_passed=assumptions_passed,
            interpretation=interp,
        )
