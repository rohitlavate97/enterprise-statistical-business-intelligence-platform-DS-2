"""Pydantic Request and Response Schemas for REST API Endpoints."""

from typing import Any
from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    """Payload for time series forecasting request."""

    historical_values: list[float] = Field(..., description="Historical time series observations", min_length=10)
    horizon: int = Field(default=5, description="Out-of-sample forecast steps", ge=1, le=30)
    alpha: float = Field(default=0.05, description="Significance level for prediction intervals")


class ForecastResponse(BaseModel):
    """Response model for forecast predictions."""

    model_order: tuple[int, int, int]
    horizon: int
    point_forecast: list[float]
    ci_lower: list[float]
    ci_upper: list[float]
    aic: float
    interpretation: str


class ExperimentEvaluateRequest(BaseModel):
    """Payload for A/B experiment evaluation."""

    experiment_name: str = Field(default="Experiment-01", description="Name of the A/B test")
    control_conversions: int = Field(..., ge=0)
    control_size: int = Field(..., gt=0)
    treatment_conversions: int = Field(..., ge=0)
    treatment_size: int = Field(..., gt=0)


class ExperimentEvaluateResponse(BaseModel):
    """Response model for A/B test evaluation."""

    experiment_name: str
    control_conversion_rate: float
    treatment_conversion_rate: float
    z_stat: float
    p_value: float
    is_statistically_significant: bool
    recommendation: str


class KPIResponse(BaseModel):
    """Response model for core business KPIs."""

    total_revenue: float
    net_profit: float
    profit_margin_pct: float
    average_order_value: float
