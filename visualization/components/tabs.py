"""Tabbed Navigation views organizing 9 statistical and business analytical domains."""

from dash import dcc, html


def build_tabs_container() -> html.Div:
    """Build tabbed navigation bar for all platform modules."""
    return html.Div(
        children=[
            dcc.Tabs(
                id="main-tabs",
                value="tab-executive",
                colors={"border": "#334155", "primary": "#38BDF8", "background": "#1E293B"},
                children=[
                    dcc.Tab(label="Executive Overview", value="tab-executive"),
                    dcc.Tab(label="Revenue Analytics", value="tab-revenue"),
                    dcc.Tab(label="Assumption Checking", value="tab-assumptions"),
                    dcc.Tab(label="Hypothesis Testing", value="tab-hypothesis"),
                    dcc.Tab(label="A/B Experimentation", value="tab-ab-testing"),
                    dcc.Tab(label="Regression Diagnostics", value="tab-regression"),
                    dcc.Tab(label="Time Series Forecasting", value="tab-forecasting"),
                    dcc.Tab(label="Streaming Statistics", value="tab-streaming"),
                    dcc.Tab(label="Business Analytics", value="tab-business"),
                ],
            ),
            html.Div(
                id="tabs-content-container",
                style={"backgroundColor": "#1E293B", "padding": "25px", "borderRadius": "0 0 8px 8px", "border": "1px solid #334155"},
            ),
        ]
    )
