"""Statistical Diagnostics Dashboard Builder (Decomposition, Violin/Box plots, Residual Q-Q plots)."""

from typing import Any
import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy import stats
from visualization.theme import apply_enterprise_theme


class StatisticalDashboardBuilder:
    """Builds statistical diagnostic and distribution Plotly figures using native Graph Objects."""

    def build_residual_qq_plot(self, residuals: list[float] | np.ndarray) -> go.Figure:
        """Create Residual Q-Q Plot comparing empirical residual quantiles against theoretical Normal quantiles."""
        res_arr = np.asarray(residuals, dtype=np.float64)
        osm, osr = stats.probplot(res_arr, dist="norm")[0]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                name="Residual Quantiles",
                marker={"color": "#38BDF8", "size": 6},
            )
        )

        # 45-degree reference line
        line_x = np.array([np.min(osm), np.max(osm)])
        line_y = np.array([np.min(osr), np.max(osr)])
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name="Normal Theoretical Line",
                line={"color": "#F43F5E", "dash": "dash", "width": 2},
            )
        )

        apply_enterprise_theme(fig, title="Residual Normal Q-Q Diagnostic Plot", height=450)
        fig.update_xaxes(title_text="Theoretical Normal Quantiles")
        fig.update_yaxes(title_text="Empirical Residual Quantiles")
        return fig

    def build_category_violin_plot(self, df_orders: pl.DataFrame, df_items: pl.DataFrame, df_products: pl.DataFrame) -> go.Figure:
        """Create category distribution violin plot using native go.Violin."""
        merged = df_items.join(df_products, on="product_id")
        categories = merged["category"].unique().to_list()

        fig = go.Figure()
        for cat in categories:
            cat_vals = merged.filter(pl.col("category") == cat)["line_subtotal"].to_list()
            fig.add_trace(
                go.Violin(
                    y=cat_vals,
                    name=cat,
                    box_visible=True,
                    points="outliers",
                )
            )

        apply_enterprise_theme(fig, title="Order Subtotal Distribution by Category", height=500)
        return fig
