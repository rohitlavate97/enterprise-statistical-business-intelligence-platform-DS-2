"""Chart Captions Generator providing plain-language statistical & business interpretations."""

from dataclasses import dataclass


@dataclass
class ChartCaption:
    """Dataclass encapsulating chart business question, statistical method, and correct interpretation."""

    chart_title: str
    business_question: str
    statistical_method: str
    correct_interpretation: str
    common_misinterpretation_warning: str


class ChartCaptionGenerator:
    """Generates mandatory plain-language interpretation captions for platform figures."""

    def get_forecast_caption(self, confidence_pct: float = 95.0) -> ChartCaption:
        """Caption for Time Series Forecast with prediction interval bands."""
        return ChartCaption(
            chart_title="Out-of-Sample Time Series Forecast",
            business_question="What is the projected future sales trend, and what range of outcomes is realistic?",
            statistical_method=f"ARIMA / Holt-Winters Time Series model with {confidence_pct:.0f}% Prediction Intervals",
            correct_interpretation=(
                f"The dashed line represents the model's central point forecast. The shaded band shows the {confidence_pct:.0f}% "
                f"prediction interval, indicating that given historical volatility, future observations are expected to fall within "
                f"this range {confidence_pct:.0f}% of the time."
            ),
            common_misinterpretation_warning=(
                "DO NOT assume the point forecast is guaranteed. Do not confuse a prediction interval (range of future individual values) "
                "with a confidence interval (range of the mean)."
            ),
        )

    def get_experiment_caption(self) -> ChartCaption:
        """Caption for A/B Experiment confidence interval results."""
        return ChartCaption(
            chart_title="A/B Experiment Multi-Metric Lift",
            business_question="Did the proposed product change cause a statistically significant improvement across key metrics?",
            statistical_method="Two-Proportion Z-Test & Independent T-Test with Benjamini-Hochberg FDR Control",
            correct_interpretation=(
                "Green bars indicate metrics where the treatment demonstrated a statistically significant lift over control "
                "after controlling for false discovery rate. A 95% CI that does not cross zero confirms significant positive impact."
            ),
            common_misinterpretation_warning=(
                "A p-value < 0.05 does NOT mean the feature will definitely generate revenue. Statistical significance measures "
                "signal-to-noise ratio, not business magnitude."
            ),
        )
