"""API Router for Business Analytics & A/B Experimentation endpoints."""

from fastapi import APIRouter, HTTPException
import polars as pl
from analytics.kpis import BusinessKPICalculator
from services.schemas import ExperimentEvaluateRequest, ExperimentEvaluateResponse, KPIResponse
from statistics.experiments.selection import ExperimentTestSelector

router = APIRouter(prefix="/analytics", tags=["Business Analytics"])
exp_selector = ExperimentTestSelector()
kpi_calc = BusinessKPICalculator()


@router.post("/kpis", response_model=KPIResponse)
def compute_kpis() -> KPIResponse:
    """Compute baseline business revenue, profit, margin %, and AOV KPIs."""
    mock_df = pl.DataFrame(
        {
            "total_amount": [100.0, 200.0, 300.0, 400.0],
            "total_cost": [60.0, 120.0, 180.0, 240.0],
            "net_profit": [40.0, 80.0, 120.0, 160.0],
        }
    )
    res = kpi_calc.calculate_revenue_metrics(mock_df)
    return KPIResponse(
        total_revenue=res["total_revenue"].value,
        net_profit=res["net_profit"].value,
        profit_margin_pct=res["profit_margin_pct"].value,
        average_order_value=res["average_order_value"].value,
    )


@router.post("/experiments/evaluate", response_model=ExperimentEvaluateResponse)
def evaluate_ab_experiment(req: ExperimentEvaluateRequest) -> ExperimentEvaluateResponse:
    """Evaluate A/B test conversion rate results using Two-Proportion Z-Test."""
    res = exp_selector.evaluate_conversion_metric(
        control_conversions=req.control_conversions,
        control_size=req.control_size,
        treatment_conversions=req.treatment_conversions,
        treatment_size=req.treatment_size,
        metric_name=req.experiment_name,
    )

    rec = "SHIP TREATMENT" if res.is_statistically_significant and res.treatment_conversion_rate > res.control_conversion_rate else "DO NOT SHIP"

    return ExperimentEvaluateResponse(
        experiment_name=req.experiment_name,
        control_conversion_rate=res.control_conversion_rate,
        treatment_conversion_rate=res.treatment_conversion_rate,
        z_stat=res.z_stat,
        p_value=res.p_value,
        is_statistically_significant=res.is_statistically_significant,
        recommendation=rec,
    )
