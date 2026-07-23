"""Plotly Enterprise Dark Theme system and shared chart building blocks."""

from typing import Any
import plotly.graph_objects as go
import plotly.io as pio

DARK_PALETTE = {
    "background": "#0F172A",
    "paper": "#1E293B",
    "text": "#F8FAFC",
    "muted_text": "#94A3B8",
    "grid": "#334155",
    "primary": "#38BDF8",
    "secondary": "#818CF8",
    "accent": "#F43F5E",
    "success": "#34D399",
    "warning": "#FBBF24",
    "info": "#A78BFA",
}

DEFAULT_COLOR_SEQUENCE = [
    "#38BDF8",  # Sky blue
    "#818CF8",  # Indigo
    "#34D399",  # Emerald
    "#F43F5E",  # Rose
    "#FBBF24",  # Amber
    "#A78BFA",  # Purple
    "#F472B6",  # Pink
]


def apply_enterprise_theme(fig: go.Figure, title: str = "", height: int = 500) -> go.Figure:
    """Apply consistent, sleek enterprise dark theme and font typography to Plotly figures."""
    fig.update_layout(
        title={
            "text": f"<b>{title}</b>" if title else "",
            "font": {"size": 18, "color": DARK_PALETTE["text"], "family": "Inter, sans-serif"},
            "x": 0.02,
            "xanchor": "left",
        },
        template="plotly_dark",
        paper_bgcolor=DARK_PALETTE["paper"],
        plot_bgcolor=DARK_PALETTE["background"],
        font={"color": DARK_PALETTE["text"], "family": "Inter, sans-serif", "size": 12},
        height=height,
        margin={"l": 50, "r": 40, "t": 60, "b": 50},
        xaxis={
            "gridcolor": DARK_PALETTE["grid"],
            "zerolinecolor": DARK_PALETTE["grid"],
            "tickfont": {"color": DARK_PALETTE["muted_text"]},
        },
        yaxis={
            "gridcolor": DARK_PALETTE["grid"],
            "zerolinecolor": DARK_PALETTE["grid"],
            "tickfont": {"color": DARK_PALETTE["muted_text"]},
        },
        colorway=DEFAULT_COLOR_SEQUENCE,
    )
    return fig
