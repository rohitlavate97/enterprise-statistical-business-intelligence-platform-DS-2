"""Correlation & Matrix Dashboard Builder (Correlation Heatmaps & Scatter Matrices)."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from visualization.theme import apply_enterprise_theme


class CorrelationDashboardBuilder:
    """Builds Correlation Heatmap and Scatter Matrix Plotly figures using native Graph Objects."""

    def build_correlation_heatmap(self, df_features: pl.DataFrame) -> go.Figure:
        """Create correlation heatmap with color scale natively in Polars/NumPy."""
        num_cols = [c for c, dtype in df_features.schema.items() if dtype in (pl.Float64, pl.Int64, pl.Float32)]
        if not num_cols:
            raise ValueError("No numeric columns found for correlation heatmap.")

        matrix_np = df_features.select(num_cols).to_numpy()
        corr_matrix = np.corrcoef(matrix_np, rowvar=False).round(3)

        fig = go.Figure(
            go.Heatmap(
                z=corr_matrix,
                x=num_cols,
                y=num_cols,
                colorscale="RdBu",
                zmin=-1.0,
                zmax=1.0,
                text=corr_matrix,
                texttemplate="%{text}",
            )
        )

        apply_enterprise_theme(fig, title="Feature Correlation Heatmap", height=500)
        return fig
