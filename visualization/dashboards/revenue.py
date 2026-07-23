"""Revenue Analytics Dashboard Builder (Time series revenue trends, channel breakdowns)."""

import plotly.graph_objects as go
import polars as pl
from visualization.theme import apply_enterprise_theme


class RevenueDashboardBuilder:
    """Builds Revenue analytics Plotly figures using native Graph Objects."""

    def build_daily_revenue_trend(self, df_orders: pl.DataFrame) -> go.Figure:
        """Build daily revenue line chart with 7-day moving average trendline."""
        daily = (
            df_orders.group_by("order_date")
            .agg(pl.col("total_amount").sum().alias("daily_revenue"))
            .sort("order_date")
            .with_columns(pl.col("daily_revenue").rolling_mean(7).alias("ma7_revenue"))
        )

        dates = daily["order_date"].to_list()
        rev_vals = daily["daily_revenue"].to_list()
        ma7_vals = daily["ma7_revenue"].to_list()

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=rev_vals,
                mode="lines",
                name="Daily Revenue",
                opacity=0.4,
                line={"color": "#38BDF8"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=ma7_vals,
                mode="lines",
                name="7-Day Moving Avg",
                line={"color": "#F43F5E", "width": 3},
            )
        )

        apply_enterprise_theme(fig, title="Daily Revenue Trend & 7-Day Moving Average", height=450)
        return fig

    def build_channel_breakdown_sunburst(self, df_orders: pl.DataFrame) -> go.Figure:
        """Build channel vs promo sunburst chart using native go.Sunburst."""
        prepared = df_orders.with_columns(
            pl.when(pl.col("is_promo_applied") == True)
            .then(pl.lit("Promotional"))
            .otherwise(pl.lit("Standard"))
            .alias("promo_status")
        )

        chan_agg = prepared.group_by("channel").agg(pl.col("total_amount").sum().alias("rev"))
        detail_agg = prepared.group_by(["channel", "promo_status"]).agg(pl.col("total_amount").sum().alias("rev"))

        labels = []
        parents = []
        values = []

        # Channel roots
        for c in chan_agg.to_dicts():
            labels.append(c["channel"])
            parents.append("")
            values.append(float(c["rev"]))

        # Promo details under channel
        for d in detail_agg.to_dicts():
            combo_id = f"{d['channel']} - {d['promo_status']}"
            labels.append(combo_id)
            parents.append(d["channel"])
            values.append(float(d["rev"]))

        fig = go.Figure(
            go.Sunburst(
                labels=labels,
                parents=parents,
                values=values,
                branchvalues="total",
            )
        )
        apply_enterprise_theme(fig, title="Channel & Promotional Revenue Sunburst", height=450)
        return fig
