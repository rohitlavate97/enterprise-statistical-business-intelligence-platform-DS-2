"""Experiment dashboard data formatter preparing data structures for Plotly visualization."""

from typing import Any
import polars as pl
from statistics.experiments.reporting import ExperimentReport


class ExperimentDashboardDataLoader:
    """Prepares structured DataFrame layers from experiment evaluation reports for Plotly UI rendering."""

    def format_report_to_dataframe(self, report: ExperimentReport) -> pl.DataFrame:
        """Convert ExperimentReport into Polars DataFrame with visual interval bounds."""
        rows = []

        for m in report.metric_reports:
            rows.append(
                {
                    "experiment_name": report.experiment_name,
                    "metric_name": m.metric_name,
                    "raw_p_value": m.raw_p_value,
                    "adjusted_p_value": m.adjusted_p_value,
                    "is_significant": m.is_significant_adjusted,
                    "lift_summary": m.lift_summary,
                    "interpretation": m.interpretation,
                }
            )

        return pl.DataFrame(rows)
