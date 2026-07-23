"""Dash Callbacks router updating tab views and responsive figures."""

import numpy as np
from dash import Input, Output, State, dcc, html
import polars as pl
from analytics.kpis import BusinessKPICalculator
from visualization.captions import ChartCaptionGenerator
from visualization.components.filters import build_filter_panel
from visualization.components.tabs import build_tabs_container
from visualization.dashboards.executive import ExecutiveDashboardBuilder
from visualization.dashboards.forecast import ForecastDashboardBuilder
from visualization.dashboards.revenue import RevenueDashboardBuilder


def register_callbacks(app) -> None:
    """Register all reactive Dash callbacks."""

    @app.callback(
        Output("main-layout-content", "children"),
        Input("reset-filters-btn", "n_clicks"),
    )
    def initialize_main_layout(n_clicks: int):
        """Render initial top-level filter panel and tabs container."""
        return [
            build_filter_panel(),
            build_tabs_container(),
        ]

    @app.callback(
        Output("tabs-content-container", "children"),
        [
            Input("main-tabs", "value"),
            Input("region-filter", "value"),
        ],
    )
    def render_tab_content(tab_name: str, region_val: str):
        """Render content for active tab."""
        caption_gen = ChartCaptionGenerator()

        if tab_name == "tab-executive":
            exec_builder = ExecutiveDashboardBuilder()
            fig_kpis = exec_builder.build_kpi_cards(
                rev=1250000.0, profit=480000.0, margin_pct=38.4, aov=185.50
            )
            return html.Div(
                children=[
                    dcc.Graph(figure=fig_kpis),
                    html.H4("Executive Performance Summary", style={"color": "#38BDF8", "marginTop": "20px"}),
                    html.P("Platform aggregated revenue and margin metrics across all active regions."),
                ]
            )

        elif tab_name == "tab-revenue":
            rev_builder = RevenueDashboardBuilder()
            # Mock orders for render
            df_mock = pl.DataFrame(
                {
                    "order_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                    "total_amount": [5000.0, 7500.0, 6200.0],
                    "channel": ["In-Store", "Online", "In-Store"],
                    "is_promo_applied": [False, True, True],
                }
            )
            fig_trend = rev_builder.build_daily_revenue_trend(df_mock)
            return html.Div(children=[dcc.Graph(figure=fig_trend)])

        elif tab_name == "tab-forecasting":
            fc_builder = ForecastDashboardBuilder()
            caption = caption_gen.get_forecast_caption(95.0)

            return html.Div(
                children=[
                    html.H3("ARIMA Out-of-Sample Sales Forecast", style={"color": "#38BDF8"}),
                    html.Div(
                        style={
                            "backgroundColor": "#0F172A",
                            "padding": "15px",
                            "borderRadius": "6px",
                            "borderLeft": "4px solid #38BDF8",
                            "marginBottom": "15px",
                        },
                        children=[
                            html.Strong(f"Business Question: {caption.business_question}"),
                            html.P(caption.correct_interpretation, style={"margin": "5px 0"}),
                            html.Small(
                                f"WARNING: {caption.common_misinterpretation_warning}",
                                style={"color": "#F43F5E"},
                            ),
                        ],
                    ),
                ]
            )

        # Default fallback view for other tabs
        return html.Div(
            children=[
                html.H3(f"Module View: {tab_name.replace('tab-', '').title()}", style={"color": "#38BDF8"}),
                html.P("Interactive statistical module interface active."),
            ]
        )
