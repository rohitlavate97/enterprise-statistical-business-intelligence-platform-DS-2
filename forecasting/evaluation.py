"""Forecast Out-of-Sample Accuracy Evaluation metrics (MAE, RMSE, MAPE) and Model Comparison."""

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class ForecastMetrics:
    """Dataclass encapsulating out-of-sample forecast accuracy metrics."""

    mae: float
    rmse: float
    mape: float
    mdape: float
    interpretation: str


@dataclass
class ModelComparisonReport:
    """Dataclass encapsulating competitive evaluation across multiple forecasting models."""

    best_model_name: str
    metrics: dict[str, ForecastMetrics]
    recommendation: str


class ForecastEvaluator:
    """Evaluates out-of-sample forecast accuracy strictly on chronological held-out test data."""

    def evaluate_forecast(
        self,
        actual: np.ndarray | list[float],
        predicted: np.ndarray | list[float],
    ) -> ForecastMetrics:
        """Compute MAE, RMSE, and MAPE out-of-sample error metrics."""
        y_true = np.asarray(actual, dtype=np.float64)
        y_pred = np.asarray(predicted, dtype=np.float64)

        if len(y_true) != len(y_pred) or len(y_true) == 0:
            raise ValueError("Actual and predicted vectors must be non-empty and equal in length.")

        errors = y_true - y_pred
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors**2)))

        # Handle zero divisions in MAPE safely
        eps = 1e-8
        non_zero_mask = np.abs(y_true) > eps
        if np.sum(non_zero_mask) > 0:
            ape = np.abs(errors[non_zero_mask] / y_true[non_zero_mask])
            mape = float(np.mean(ape) * 100.0)
            mdape = float(np.median(ape) * 100.0)
        else:
            mape, mdape = 0.0, 0.0

        interp = (
            f"Out-of-Sample Metrics: MAE = {mae:.4f}, RMSE = {rmse:.4f}, MAPE = {mape:.2f}% (Median APE = {mdape:.2f}%)."
        )

        return ForecastMetrics(
            mae=mae,
            rmse=rmse,
            mape=mape,
            mdape=mdape,
            interpretation=interp,
        )

    def compare_models(self, model_predictions: dict[str, tuple[list[float], list[float]]]) -> ModelComparisonReport:
        """Compare multiple forecasting models by RMSE on the same test dataset."""
        metrics_map = {}
        best_rmse = float("inf")
        best_name = ""

        for model_name, (actual, predicted) in model_predictions.items():
            metrics = self.evaluate_forecast(actual, predicted)
            metrics_map[model_name] = metrics
            if metrics.rmse < best_rmse:
                best_rmse = metrics.rmse
                best_name = model_name

        rec = f"Select '{best_name}' model as it achieved lowest out-of-sample RMSE ({best_rmse:.4f})."

        return ModelComparisonReport(
            best_model_name=best_name,
            metrics=metrics_map,
            recommendation=rec,
        )
