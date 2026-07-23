"""Integration tests for FastAPI REST API endpoints using TestClient."""

from fastapi.testclient import TestClient
import pytest
from services.app import app

client = TestClient(app)


def test_health_check_endpoint() -> None:
    """Assert /health endpoint returns 200 OK and status HEALTHY."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "HEALTHY", "version": "1.0.0"}


def test_compute_kpis_endpoint() -> None:
    """Assert /analytics/kpis endpoint calculates KPIs."""
    response = client.post("/analytics/kpis")
    assert response.status_code == 200
    data = response.json()
    assert data["total_revenue"] == 1000.0
    assert data["net_profit"] == 400.0
    assert data["profit_margin_pct"] == 40.0
    assert data["average_order_value"] == 250.0


def test_evaluate_ab_experiment_endpoint() -> None:
    """Assert /analytics/experiments/evaluate endpoint processes A/B test payload."""
    payload = {
        "experiment_name": "Button Test",
        "control_conversions": 100,
        "control_size": 1000,
        "treatment_conversions": 160,
        "treatment_size": 1000,
    }
    response = client.post("/analytics/experiments/evaluate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["experiment_name"] == "Button Test"
    assert data["is_statistically_significant"] is True
    assert data["recommendation"] == "SHIP TREATMENT"


def test_evaluate_ab_experiment_validation_error() -> None:
    """Assert /analytics/experiments/evaluate returns 422 on invalid negative size."""
    payload = {
        "experiment_name": "Invalid Test",
        "control_conversions": 100,
        "control_size": 0,  # Must be > 0
        "treatment_conversions": 160,
        "treatment_size": 1000,
    }
    response = client.post("/analytics/experiments/evaluate", json=payload)
    assert response.status_code == 422


def test_forecasting_predict_endpoint() -> None:
    """Assert /forecasting/predict endpoint returns forecast predictions and confidence intervals."""
    payload = {
        "historical_values": [10.0, 12.0, 15.0, 18.0, 22.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0],
        "horizon": 3,
        "alpha": 0.05,
    }
    response = client.post("/forecasting/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["horizon"] == 3
    assert len(data["point_forecast"]) == 3
    assert len(data["ci_lower"]) == 3
    assert len(data["ci_upper"]) == 3


def test_forecasting_predict_short_series_error() -> None:
    """Assert /forecasting/predict returns 422 on insufficient historical data length."""
    payload = {
        "historical_values": [10.0, 12.0],  # Min items required = 10
        "horizon": 3,
    }
    response = client.post("/forecasting/predict", json=payload)
    assert response.status_code == 422
