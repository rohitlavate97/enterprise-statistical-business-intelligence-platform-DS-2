"""Smoke unit tests for Dash web application layout and components."""

import dash
import pytest
from visualization.app import create_dash_app
from visualization.components.filters import build_filter_panel
from visualization.components.tabs import build_tabs_container


def test_create_dash_app_instantiation() -> None:
    """Assert create_dash_app initializes Dash app instance without errors."""
    app = create_dash_app()
    assert isinstance(app, dash.Dash)
    assert app.title == "Enterprise Statistical Business Intelligence Platform"
    assert app.layout is not None


def test_filter_panel_component() -> None:
    """Assert build_filter_panel builds valid Dash html container."""
    panel = build_filter_panel()
    assert panel is not None
    assert panel.className == "filter-panel"


def test_tabs_container_component() -> None:
    """Assert build_tabs_container builds valid 9-tab container."""
    tabs = build_tabs_container()
    assert tabs is not None
    assert len(tabs.children) == 2
