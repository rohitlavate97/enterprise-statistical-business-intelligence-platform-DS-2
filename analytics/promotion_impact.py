"""Quasi-experimental Promotion Impact Evaluator using Difference-in-Differences (Diff-in-Diff) methodology."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from statistics.tests.ttest import TwoSampleTestEngine


@dataclass
class PromotionImpactResult:
    """Dataclass encapsulating quasi-experimental Difference-in-Differences promotion evaluation."""

    promo_name: str
    control_before_mean: float
    control_after_mean: float
    treatment_before_mean: float
    treatment_after_mean: float
    raw_before_after_lift: float
    diff_in_diff_causal_lift: float
    p_value: float
    is_statistically_significant: bool
    interpretation: str


class PromotionImpactAnalyzer:
    """Quasi-experimental Difference-in-Differences (DiD) analyzer eliminating seasonality confounding."""

    def __init__(self) -> None:
        self.two_sample_engine = TwoSampleTestEngine()

    def evaluate_promotion_impact(
        self,
        treatment_before: pl.Series | np.ndarray | list[float],
        treatment_after: pl.Series | np.ndarray | list[float],
        control_before: pl.Series | np.ndarray | list[float],
        control_after: pl.Series | np.ndarray | list[float],
        promo_name: str = "Promotional Campaign",
        alpha: float = 0.05,
    ) -> PromotionImpactResult:
        """Calculate true causal promotion lift via Difference-in-Differences: (T_after - T_before) - (C_after - C_before)."""
        t_bef = np.asarray(treatment_before, dtype=np.float64)
        t_aft = np.asarray(treatment_after, dtype=np.float64)
        c_bef = np.asarray(control_before, dtype=np.float64)
        c_aft = np.asarray(control_after, dtype=np.float64)

        mean_tb = float(np.mean(t_bef))
        mean_ta = float(np.mean(t_aft))
        mean_cb = float(np.mean(c_bef))
        mean_ca = float(np.mean(c_aft))

        raw_lift = mean_ta - mean_tb
        control_trend = mean_ca - mean_cb
        did_lift = raw_lift - control_trend  # True causal effect removing seasonality trend

        # Delta vectors for statistical significance test
        delta_treatment = t_aft[: min(len(t_aft), len(t_bef))] - t_bef[: min(len(t_aft), len(t_bef))]
        delta_control = c_aft[: min(len(c_aft), len(c_bef))] - c_bef[: min(len(c_aft), len(c_bef))]

        test_res = self.two_sample_engine.compare_independent_samples(
            delta_treatment, delta_control, alpha=alpha
        )

        interp = (
            f"DiD Quasi-Experimental Analysis for '{promo_name}': Naive before/after lift = {raw_lift:+.2f}, "
            f"Control trend = {control_trend:+.2f}, True Causal DiD Lift = {did_lift:+.2f} "
            f"(p-val = {test_res.p_value:.4e}). "
            f"{'Causal promotion impact is statistically significant.' if test_res.is_rejected else 'No statistically significant causal lift after controlling for seasonality.'}"
        )

        return PromotionImpactResult(
            promo_name=promo_name,
            control_before_mean=float(np.round(mean_cb, 2)),
            control_after_mean=float(np.round(mean_ca, 2)),
            treatment_before_mean=float(np.round(mean_tb, 2)),
            treatment_after_mean=float(np.round(mean_ta, 2)),
            raw_before_after_lift=float(np.round(raw_lift, 2)),
            diff_in_diff_causal_lift=float(np.round(did_lift, 2)),
            p_value=float(test_res.p_value),
            is_statistically_significant=test_res.is_rejected,
            interpretation=interp,
        )
