"""API Router for Time Series Forecasting endpoints."""

from fastapi import APIRouter, HTTPException
from forecasting.arima import ARIMAForecaster
from services.schemas import ForecastRequest, ForecastResponse

router = APIRouter(prefix="/forecasting", tags=["Forecasting"])
forecaster = ARIMAForecaster()


@router.post("/predict", response_model=ForecastResponse)
def predict_time_series(req: ForecastRequest) -> ForecastResponse:
    """Generate ARIMA point forecast and prediction intervals for input time series."""
    try:
        res = forecaster.fit_predict(
            train_data=req.historical_values,
            horizon=req.horizon,
            alpha=req.alpha,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Forecasting engine error: {str(e)}")

    return ForecastResponse(
        model_order=res.model_order,
        horizon=res.horizon,
        point_forecast=res.forecast_values,
        ci_lower=res.ci_lower,
        ci_upper=res.ci_upper,
        aic=res.aic,
        interpretation=res.interpretation,
    )
