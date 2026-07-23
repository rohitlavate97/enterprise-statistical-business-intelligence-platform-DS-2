"""Forecast Dashboard Builder (Confidence/Prediction Interval Shaded Bands & Out-of-Sample evaluation)."""

import plotly.graph_objects as go
from forecasting.arima import ARIMAForecastResult
from visualization.theme import apply_enterprise_theme


class ForecastDashboardBuilder:
    """Builds Time Series Forecast Plotly figures with confidence interval bands."""

    def build_forecast_plot(
        self,
        historical_dates: list[str],
        historical_values: list[float],
        forecast_dates: list[str],
        forecast_res: ARIMAForecastResult,
    ) -> go.Figure:
        """Create time series plot displaying historical values, point forecast, and 95% prediction interval band."""
        fig = go.Figure()

        # 1. Historical Actuals
        fig.add_trace(
            go.Scatter(
                x=historical_dates,
                y=historical_values,
                mode="lines",
                name="Historical Actuals",
                line={"color": "#38BDF8", "width": 2},
            )
        )

        # 2. Shaded Confidence / Prediction Interval Band (Upper + Lower)
        fig.add_trace(
            go.Scatter(
                x=forecast_dates + forecast_dates[::-1],
                y=forecast_res.ci_upper + forecast_res.ci_lower[::-1],
                fill="toself",
                fillcolor="rgba(244, 63, 94, 0.2)",
                line={"color": "rgba(255,255,255,0)"},
                hoverinfo="skip",
                showlegend=True,
                name="95% Prediction Interval",
            )
        )

        # 3. Point Forecast Line
        fig.add_trace(
            go.Scatter(
                x=forecast_dates,
                y=forecast_res.forecast_values,
                mode="lines+markers",
                name="Forecast Point Estimate",
                line={"color": "#F43F5E", "width": 3, "dash": "dash"},
            )
        )

        apply_enterprise_theme(
            fig,
            title=f"Out-of-Sample Time Series Forecast (AIC = {forecast_res.aic:.1f})",
            height=500,
        )
        return fig
