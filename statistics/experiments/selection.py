"""A/B experiment test selection engine routing continuous vs binary conversion metrics."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats
from statistics.tests.ttest import HypothesisTestResult, TwoSampleTestEngine


@dataclass
class ProportionTestResult:
    """Dataclass encapsulating two-proportion z-test A/B test results."""

    test_name: str
    control_cr: float
    treatment_cr: float
    absolute_lift: float
    relative_lift: float
    z_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    is_rejected: bool
    interpretation: str


class ExperimentTestSelector:
    """Automatic test selection engine for A/B experiment metrics."""

    def __init__(self) -> None:
        self.two_sample_engine = TwoSampleTestEngine()

    def evaluate_continuous_metric(
        self,
        control_data: pl.Series | np.ndarray | list[float],
        treatment_data: pl.Series | np.ndarray | list[float],
        alpha: float = 0.05,
    ) -> HypothesisTestResult:
        """Route continuous metric A/B comparison through assumption-checking TwoSampleTestEngine."""
        return self.two_sample_engine.compare_independent_samples(
            treatment_data, control_data, alpha=alpha
        )

    def evaluate_binary_metric(
        self,
        control_conversions: int,
        control_total: int,
        treatment_conversions: int,
        treatment_total: int,
        alpha: float = 0.05,
    ) -> ProportionTestResult:
        """Evaluate binary conversion rate metric using Two-Proportion Z-Test."""
        p_c = control_conversions / control_total
        p_t = treatment_conversions / treatment_total

        abs_lift = p_t - p_c
        rel_lift = (p_t - p_c) / p_c if p_c > 0 else 0.0

        p_pooled = (control_conversions + treatment_conversions) / (control_total + treatment_total)
        se_pooled = np.sqrt(p_pooled * (1.0 - p_pooled) * (1.0 / control_total + 1.0 / treatment_total))

        z_stat = float(abs_lift / se_pooled) if se_pooled > 0 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

        # Unpooled standard error for 95% Confidence Interval
        se_unpooled = np.sqrt(p_c * (1.0 - p_c) / control_total + p_t * (1.0 - p_t) / treatment_total)
        z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
        ci_low = float(abs_lift - z_crit * se_unpooled)
        ci_high = float(abs_lift + z_crit * se_unpooled)

        is_rejected = p_val < alpha

        interp = (
            f"Two-Proportion Z-Test p-val={p_val:.4e} < {alpha}: Treatment conversion ({p_t:.2%}) "
            f"statistically significantly different from Control ({p_c:.2%}). "
            f"Relative lift = {rel_lift:+.2%}. 95% CI for difference: [{ci_low:+.4f}, {ci_high:+.4f}]."
            if is_rejected
            else f"Two-Proportion Z-Test p-val={p_val:.4e} >= {alpha}: No statistically significant difference "
            f"in conversion rate (Control={p_c:.2%}, Treatment={p_t:.2%})."
        )

        return ProportionTestResult(
            test_name="Two-Proportion Z-Test",
            control_cr=p_c,
            treatment_cr=p_t,
            absolute_lift=abs_lift,
            relative_lift=rel_lift,
            z_statistic=z_stat,
            p_value=p_val,
            ci_lower=ci_low,
            ci_upper=ci_high,
            is_rejected=is_rejected,
            interpretation=interp,
        )
