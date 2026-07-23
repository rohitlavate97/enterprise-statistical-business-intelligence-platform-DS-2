"""A/B experiment multi-metric reporting and multiple comparison correction layer."""

from dataclasses import dataclass
from typing import Any
from statistics.experiments.selection import ExperimentTestSelector
from statistics.tests.corrections import MultipleComparisonCorrector


@dataclass
class MetricReport:
    """Dataclass encapsulating individual metric evaluation within an experiment."""

    metric_name: str
    raw_p_value: float
    adjusted_p_value: float
    is_significant_adjusted: bool
    lift_summary: str
    interpretation: str


@dataclass
class ExperimentReport:
    """Dataclass encapsulating complete A/B experiment evaluation report."""

    experiment_name: str
    correction_method: str
    alpha: float
    metric_reports: list[MetricReport]
    overall_recommendation: str


class ExperimentReporter:
    """Generates enterprise-grade A/B experiment evaluation reports with multi-metric correction."""

    def __init__(self) -> None:
        self.selector = ExperimentTestSelector()
        self.corrector = MultipleComparisonCorrector()

    def evaluate_experiment(
        self,
        experiment_name: str,
        metric_evaluations: list[dict[str, Any]],
        correction_method: str = "benjamini-hochberg",
        alpha: float = 0.05,
    ) -> ExperimentReport:
        """Evaluate multi-metric A/B experiment, applying p-value correction across metrics."""
        if not metric_evaluations:
            raise ValueError("Experiment evaluation requires at least one metric.")

        raw_p_values = []
        parsed_metrics = []

        for m in metric_evaluations:
            m_name = m["metric_name"]
            m_type = m.get("type", "continuous")

            if m_type == "binary":
                res_bin = self.selector.evaluate_binary_metric(
                    control_conversions=m["control_conversions"],
                    control_total=m["control_total"],
                    treatment_conversions=m["treatment_conversions"],
                    treatment_total=m["treatment_total"],
                    alpha=alpha,
                )
                raw_p_values.append(res_bin.p_value)
                parsed_metrics.append(
                    {
                        "name": m_name,
                        "raw_p": res_bin.p_value,
                        "lift": f"Relative Lift: {res_bin.relative_lift:+.2%}",
                        "base_interp": res_bin.interpretation,
                    }
                )
            else:
                res_cont = self.selector.evaluate_continuous_metric(
                    control_data=m["control_data"],
                    treatment_data=m["treatment_data"],
                    alpha=alpha,
                )
                raw_p_values.append(res_cont.p_value)
                parsed_metrics.append(
                    {
                        "name": m_name,
                        "raw_p": res_cont.p_value,
                        "lift": f"{res_cont.effect_size_name}: {res_cont.effect_size_val:.4f}",
                        "base_interp": res_cont.interpretation,
                    }
                )

        # Apply multi-metric p-value correction
        corr_res = self.corrector.adjust_p_values(
            raw_p_values, method=correction_method, alpha=alpha
        )

        reports = []
        any_significant = False

        for i, item in enumerate(parsed_metrics):
            p_adj = corr_res.adjusted_p_values[i]
            is_sig = corr_res.significant_flags[i]
            if is_sig:
                any_significant = True

            interp = (
                f"{item['name']}: Adjusted p-value ({corr_res.method}) = {p_adj:.4e} < {alpha}. "
                f"Statistically significant result after multi-metric correction."
                if is_sig
                else f"{item['name']}: Adjusted p-value ({corr_res.method}) = {p_adj:.4e} >= {alpha}. "
                f"No significant effect detected after multi-metric correction."
            )

            reports.append(
                MetricReport(
                    metric_name=item["name"],
                    raw_p_value=item["raw_p"],
                    adjusted_p_value=p_adj,
                    is_significant_adjusted=is_sig,
                    lift_summary=item["lift"],
                    interpretation=interp,
                )
            )

        recommendation = (
            "LAUNCH TREATMENT: Statistically significant improvement confirmed on target metric(s) "
            "after controlling for false discovery rate."
            if any_significant
            else "DO NOT LAUNCH / CONTINUE TESTING: No statistically significant improvement detected."
        )

        return ExperimentReport(
            experiment_name=experiment_name,
            correction_method=corr_res.method,
            alpha=alpha,
            metric_reports=reports,
            overall_recommendation=recommendation,
        )
