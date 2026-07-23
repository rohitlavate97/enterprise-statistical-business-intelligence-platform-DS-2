"""Executive Dashboard Builder (KPI Summary Cards, Revenue Trends, Regional Sunburst)."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from visualization.theme import DARK_PALETTE, apply_enterprise_theme


class ExecutiveDashboardBuilder:
    """Builds Executive overview Plotly figures."""

    def build_kpi_cards(self, rev: float, profit: float, margin_pct: float, aov: float) -> go.Figure:
        """Create 4-card executive KPI summary indicator figure."""
        fig = go.Figure()

        fig.add_trace(
            go.Indicator(
                mode="number",
                value=rev,
                number={"prefix": "$", "valueformat": ",.0f"},
                title={"text": "Total Revenue"},
                domain={"x": [0, 0.23], "y": [0, 1]},
            )
        )
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=profit,
                number={"prefix": "$", "valueformat": ",.0f"},
                title={"text": "Net Profit"},
                domain={"x": [0.25, 0.48], "y": [0, 1]},
            )
        )
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=margin_pct,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Profit Margin"},
                domain={"x": [0.50, 0.73], "y": [0, 1]},
            )
        )
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=aov,
                number={"prefix": "$", "valueformat": ".2f"},
                title={"text": "Average Order Value"},
                domain={"x": [0.75, 1.0], "y": [0, 1]},
            )
        )

        apply_enterprise_theme(fig, title="Executive KPI Overview", height=200)
        return fig

    def build_revenue_treemap(self, df_orders: pl.DataFrame, df_stores: pl.DataFrame) -> go.Figure:
        """Create Store & Region Revenue Treemap."""
        merged = df_orders.join(df_stores, on="store_id").to_pandas()
        fig = px.treemap(
            merged,
            path=["region", "store_type", "store_id"],
            values="total_amount",
            color="net_profit",
            color_continuous_scale="Viridis",
            title="Revenue & Profit Hierarchy Treemap",
        )
        apply_enterprise_theme(fig, title="Revenue & Profit Hierarchy by Region & Store Type", height=500)
        return fig
