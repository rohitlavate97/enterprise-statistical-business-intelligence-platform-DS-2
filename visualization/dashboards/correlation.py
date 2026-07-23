"""Correlation & Matrix Dashboard Builder (Correlation Heatmaps & Scatter Matrices)."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from visualization.theme import apply_enterprise_theme


class CorrelationDashboardBuilder:
    """Builds Correlation Heatmap and Scatter Matrix Plotly figures."""

    def build_correlation_heatmap(self, df_features: pl.DataFrame) -> go.Figure:
        """Create correlation heatmap with color scale."""
        num_cols = [c for c, dtype in df_features.schema.items() if dtype in (pl.Float64, pl.Int64, pl.Float32)]
        corr_matrix = df_features.select(num_cols).to_pandas().corr().round(3)

        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title="Feature Correlation Matrix Heatmap",
        )
        apply_enterprise_theme(fig, title="Feature Correlation Heatmap", height=500)
        return fig
