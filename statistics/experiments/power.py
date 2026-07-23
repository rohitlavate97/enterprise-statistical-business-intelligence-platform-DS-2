"""A/B Testing Power Analysis & Sample Size Calculator."""

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy import stats


@dataclass
class PowerAnalysisResult:
    """Dataclass encapsulating pre-experiment power and sample size calculations."""

    metric_type: str  # "continuous" vs "proportion"
    target_power: float
    alpha: float
    mde_relative: float  # e.g., 0.05 for 5% relative lift
    required_sample_size_per_group: int
    total_required_sample_size: int
    interpretation: str


class PowerCalculator:
    """Pre-registration sample size and statistical power calculator for A/B experiments."""

    def calculate_sample_size_continuous(
        self,
        baseline_mean: float,
        baseline_std: float,
        mde_relative: float = 0.05,
        target_power: float = 0.80,
        alpha: float = 0.05,
    ) -> PowerAnalysisResult:
        """Calculate required sample size per group for continuous metrics (e.g., AOV, Revenue per User)."""
        if baseline_mean <= 0 or baseline_std <= 0:
            raise ValueError("Baseline mean and std must be strictly positive.")

        delta = baseline_mean * mde_relative  # Absolute difference
        effect_size = delta / baseline_std  # Cohen's d

        z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
        z_beta = stats.norm.ppf(target_power)

        # Formula: n = 2 * ((z_alpha + z_beta) / effect_size)^2
        n_per_group = int(np.ceil(2.0 * ((z_alpha + z_beta) / effect_size) ** 2))

        interp = (
            f"To detect a relative MDE of {mde_relative:.1%} (absolute lift = {delta:.4f}) with "
            f"{target_power:.0%} power at alpha={alpha}, you need at least {n_per_group:,} "
            f"samples per variation ({n_per_group * 2:,} total)."
        )

        return PowerAnalysisResult(
            metric_type="continuous",
            target_power=target_power,
            alpha=alpha,
            mde_relative=mde_relative,
            required_sample_size_per_group=n_per_group,
            total_required_sample_size=n_per_group * 2,
            interpretation=interp,
        )

    def calculate_sample_size_proportion(
        self,
        baseline_conversion_rate: float,
        mde_relative: float = 0.05,
        target_power: float = 0.80,
        alpha: float = 0.05,
    ) -> PowerAnalysisResult:
        """Calculate required sample size per group for binary metrics (e.g., Conversion Rate)."""
        p1 = baseline_conversion_rate
        if not 0.0 < p1 < 1.0:
            raise ValueError("Baseline conversion rate must be between 0.0 and 1.0 exclusive.")

        p2 = p1 * (1.0 + mde_relative)
        p_avg = (p1 + p2) / 2.0

        z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
        z_beta = stats.norm.ppf(target_power)

        numerator = z_alpha * np.sqrt(2 * p_avg * (1.0 - p_avg)) + z_beta * np.sqrt(
            p1 * (1.0 - p1) + p2 * (1.0 - p2)
        )
        n_per_group = int(np.ceil((numerator / (p2 - p1)) ** 2))

        interp = (
            f"To detect a relative conversion lift of {mde_relative:.1%} (from {p1:.2%} to {p2:.2%}) "
            f"with {target_power:.0%} power at alpha={alpha}, you need {n_per_group:,} users per group."
        )

        return PowerAnalysisResult(
            metric_type="proportion",
            target_power=target_power,
            alpha=alpha,
            mde_relative=mde_relative,
            required_sample_size_per_group=n_per_group,
            total_required_sample_size=n_per_group * 2,
            interpretation=interp,
        )
