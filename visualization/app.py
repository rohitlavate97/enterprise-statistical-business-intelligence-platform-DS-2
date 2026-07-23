"""Enterprise Statistical Business Intelligence Dashboard Web Application."""

from typing import Any
import dash
from dash import dcc, html


from visualization.callbacks import register_callbacks


def create_dash_app() -> dash.Dash:
    """Instantiate and configure the Enterprise Dash Web Application."""
    app = dash.Dash(
        __name__,
        title="Enterprise Statistical Business Intelligence Platform",
        suppress_callback_exceptions=True,
    )

    app.layout = html.Div(
        className="app-container",
        style={
            "backgroundColor": "#0F172A",
            "color": "#F8FAFC",
            "minHeight": "100vh",
            "fontFamily": "Inter, sans-serif",
            "padding": "20px",
        },
        children=[
            # Header Bar
            html.Div(
                className="header-bar",
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "center",
                    "borderBottom": "1px solid #334155",
                    "paddingBottom": "15px",
                    "marginBottom": "20px",
                },
                children=[
                    html.Div(
                        children=[
                            html.H1(
                                "Enterprise Statistical Business Intelligence Platform",
                                style={"margin": 0, "fontSize": "24px", "fontWeight": "700", "color": "#38BDF8"},
                            ),
                            html.P(
                                "Rigorous Statistical Inference, A/B Experimentation & Real-Time Streaming Analytics",
                                style={"margin": 0, "color": "#94A3B8", "fontSize": "14px"},
                            ),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Span("Environment: ", style={"color": "#94A3B8"}),
                            html.Span(
                                "PRODUCTION-READY (v1.0)",
                                style={
                                    "backgroundColor": "#1E293B",
                                    "color": "#34D399",
                                    "padding": "6px 12px",
                                    "borderRadius": "6px",
                                    "fontWeight": "600",
                                    "border": "1px solid #334155",
                                },
                            ),
                        ]
                    ),
                ],
            ),
            # Main Layout Area (Filters + Tabs)
            html.Div(id="main-layout-content", children=[]),
        ],
    )

    register_callbacks(app)
    return app


if __name__ == "__main__":
    app = create_dash_app()
    app.run(host="0.0.0.0", port=8050, debug=True)
