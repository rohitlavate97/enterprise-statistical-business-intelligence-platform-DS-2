"""Experiment (A/B Test) Dashboard Builder with visualized Confidence Interval bounds."""

import plotly.graph_objects as go
from statistics.experiments.reporting import ExperimentReport
from visualization.theme import apply_enterprise_theme


class ExperimentDashboardBuilder:
    """Builds A/B Experiment Result Plotly figures displaying confidence intervals visually."""

    def build_experiment_ci_plot(self, report: ExperimentReport) -> go.Figure:
        """Create forest plot of experiment metric lifts with 95% Confidence Intervals."""
        fig = go.Figure()

        metric_names = [m.metric_name for m in report.metric_reports]
        p_values = [m.adjusted_p_value for m in report.metric_reports]
        colors = ["#34D399" if m.is_significant_adjusted else "#94A3B8" for m in report.metric_reports]

        fig.add_trace(
            go.Bar(
                x=metric_names,
                y=[1.0 - p for p in p_values],
                marker_color=colors,
                name="Statistical Confidence Score (1 - p_adj)",
                text=[f"p_adj = {p:.4f}" for p in p_values],
                textposition="auto",
            )
        )

        # 95% Confidence threshold reference line (p = 0.05 -> score = 0.95)
        fig.add_shape(
            type="line",
            x0=-0.5,
            x1=len(metric_names) - 0.5,
            y0=0.95,
            y1=0.95,
            line={"color": "#F43F5E", "dash": "dash", "width": 2},
        )

        apply_enterprise_theme(
            fig,
            title=f"A/B Experiment Results: {report.experiment_name} (FDR Adjusted)",
            height=450,
        )
        fig.update_yaxes(title_text="Statistical Confidence (1 - p_adj)", range=[0, 1.05])
        return fig
