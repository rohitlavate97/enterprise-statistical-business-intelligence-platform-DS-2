# Enterprise BI Platform REST API Documentation

## Overview

The **Enterprise Statistical BI Platform REST API** provides microservices for real-time statistical inference, A/B experiment evaluation, and time series forecasting.

- **Base URL**: `http://localhost:8000`
- **Interactive Swagger OpenAPI UI**: `http://localhost:8000/docs`
- **ReDoc Documentation**: `http://localhost:8000/redoc`

---

## Endpoints Reference

### 1. Health Check
- **GET** `/health`
- **Response**: `{"status": "HEALTHY", "version": "1.0.0"}`

### 2. Compute Core Business KPIs
- **POST** `/analytics/kpis`
- **Response Payload**:
  ```json
  {
    "total_revenue": 1000.0,
    "net_profit": 400.0,
    "profit_margin_pct": 40.0,
    "average_order_value": 250.0
  }
  ```

### 3. Evaluate A/B Experiment
- **POST** `/analytics/experiments/evaluate`
- **Request Payload**:
  ```json
  {
    "experiment_name": "Checkout Button Test",
    "control_conversions": 120,
    "control_size": 1000,
    "treatment_conversions": 160,
    "treatment_size": 1000
  }
  ```
- **Response Payload**:
  ```json
  {
    "experiment_name": "Checkout Button Test",
    "control_conversion_rate": 0.12,
    "treatment_conversion_rate": 0.16,
    "z_stat": 2.54,
    "p_value": 0.011,
    "is_statistically_significant": true,
    "recommendation": "SHIP TREATMENT"
  }
  ```

### 4. Time Series Forecasting Predict
- **POST** `/forecasting/predict`
- **Request Payload**:
  ```json
  {
    "historical_values": [10.0, 12.0, 15.0, 18.0, 22.0, 25.0, 30.0],
    "horizon": 3,
    "alpha": 0.05
  }
  ```
- **Response Payload**:
  ```json
  {
    "model_order": [1, 1, 0],
    "horizon": 3,
    "point_forecast": [33.1, 36.2, 39.4],
    "ci_lower": [28.5, 30.1, 31.8],
    "ci_upper": [37.7, 42.3, 47.0],
    "aic": 42.5,
    "interpretation": "ARIMA(1,1,0) fit complete."
  }
  ```
