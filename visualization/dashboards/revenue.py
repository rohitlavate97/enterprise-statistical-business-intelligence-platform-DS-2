"""Revenue Analytics Dashboard Builder (Time series revenue trends, channel breakdowns)."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from visualization.theme import apply_enterprise_theme


class RevenueDashboardBuilder:
    """Builds Revenue analytics Plotly figures."""

    def build_daily_revenue_trend(self, df_orders: pl.DataFrame) -> go.Figure:
        """Build daily revenue line chart with 7-day moving average trendline."""
        daily = (
            df_orders.group_by("order_date")
            .agg(pl.col("total_amount").sum().alias("daily_revenue"))
            .sort("order_date")
            .with_columns(pl.col("daily_revenue").rolling_mean(7).alias("ma7_revenue"))
            .to_pandas()
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=daily["order_date"],
                y=daily["daily_revenue"],
                mode="lines",
                name="Daily Revenue",
                opacity=0.4,
                line={"color": "#38BDF8"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["order_date"],
                y=daily["ma7_revenue"],
                mode="lines",
                name="7-Day Moving Avg",
                line={"color": "#F43F5E", "width": 3},
            )
        )

        apply_enterprise_theme(fig, title="Daily Revenue Trend & 7-Day Moving Average", height=450)
        return fig

    def build_channel_breakdown_sunburst(self, df_orders: pl.DataFrame) -> go.Figure:
        """Build channel vs promo sunburst chart."""
        df_pd = (
            df_orders.with_columns(
                pl.when(pl.col("is_promo_applied") == True)
                .then(pl.lit("Promotional"))
                .otherwise(pl.lit("Standard"))
                .alias("promo_status")
            )
            .group_by(["channel", "promo_status"])
            .agg(pl.col("total_amount").sum().alias("total_revenue"))
            .to_pandas()
        )

        fig = px.sunburst(
            df_pd,
            path=["channel", "promo_status"],
            values="total_revenue",
            color="total_revenue",
            color_continuous_scale="Blues",
        )
        apply_enterprise_theme(fig, title="Channel & Promotional Revenue Sunburst", height=450)
        return fig
