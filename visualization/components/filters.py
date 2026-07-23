"""Global Dashboard Filters component (Date range, Region, Store, Channel, Clear button)."""

from dash import dcc, html


def build_filter_panel() -> html.Div:
    """Build global reactive filter sidebar panel."""
    return html.Div(
        className="filter-panel",
        style={
            "backgroundColor": "#1E293B",
            "padding": "20px",
            "borderRadius": "8px",
            "border": "1px solid #334155",
            "marginBottom": "20px",
        },
        children=[
            html.H3("Global Filters", style={"margin": "0 0 15px 0", "fontSize": "16px", "color": "#38BDF8"}),
            html.Div(
                style={"display": "flex", "gap": "20px", "flexWrap": "wrap", "alignItems": "flex-end"},
                children=[
                    # Date Range Filter
                    html.Div(
                        children=[
                            html.Label("Date Range", style={"fontSize": "12px", "color": "#94A3B8"}),
                            dcc.DatePickerRange(
                                id="date-picker-range",
                                start_date="2024-01-01",
                                end_date="2024-12-31",
                                display_format="YYYY-MM-DD",
                                style={"marginTop": "5px"},
                            ),
                        ]
                    ),
                    # Region Dropdown
                    html.Div(
                        style={"minWidth": "180px"},
                        children=[
                            html.Label("Region", style={"fontSize": "12px", "color": "#94A3B8"}),
                            dcc.Dropdown(
                                id="region-filter",
                                options=[
                                    {"label": "All Regions", "value": "ALL"},
                                    {"label": "North", "value": "North"},
                                    {"label": "South", "value": "South"},
                                    {"label": "East", "value": "East"},
                                    {"label": "West", "value": "West"},
                                ],
                                value="ALL",
                                clearable=False,
                                style={"color": "#000000", "marginTop": "5px"},
                            ),
                        ],
                    ),
                    # Channel Checkboxes
                    html.Div(
                        children=[
                            html.Label("Sales Channel", style={"fontSize": "12px", "color": "#94A3B8"}),
                            dcc.Checklist(
                                id="channel-filter",
                                options=[
                                    {"label": " In-Store", "value": "In-Store"},
                                    {"label": " Online", "value": "Online"},
                                ],
                                value=["In-Store", "Online"],
                                inline=True,
                                style={"marginTop": "10px", "fontSize": "14px"},
                            ),
                        ]
                    ),
                    # Clear Filters Button
                    html.Button(
                        "Reset Filters",
                        id="reset-filters-btn",
                        n_clicks=0,
                        style={
                            "backgroundColor": "#334155",
                            "color": "#F8FAFC",
                            "border": "none",
                            "padding": "8px 16px",
                            "borderRadius": "6px",
                            "cursor": "pointer",
                            "fontWeight": "600",
                        },
                    ),
                ],
            ),
        ],
    )
