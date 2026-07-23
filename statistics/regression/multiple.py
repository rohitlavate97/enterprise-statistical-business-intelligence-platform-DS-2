"""Multiple Linear Regression Engine with Variance Inflation Factor (VIF) multicollinearity checks."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from statistics.regression.ols import OLSRegressionEngine, OLSRegressionResult


@dataclass
class MulticollinearityReport:
    """Dataclass encapsulating feature-level VIF values and collinearity risk flags."""

    vif_scores: dict[str, float]
    multicollinear_features: list[str]  # VIF > 10.0
    has_high_multicollinearity: bool
    interpretation: str


@dataclass
class MultipleRegressionResult:
    """Dataclass encapsulating multiple linear regression results and VIF multicollinearity report."""

    ols_result: OLSRegressionResult
    multicollinearity: MulticollinearityReport


class MultipleRegressionEngine:
    """Multiple Linear Regression engine featuring automated VIF multicollinearity detection."""

    def __init__(self) -> None:
        self.ols_engine = OLSRegressionEngine()

    def calculate_vif(self, X: pl.DataFrame | np.ndarray, feature_names: list[str] | None = None) -> MulticollinearityReport:
        """Calculate Variance Inflation Factor (VIF) for each explanatory feature."""
        if isinstance(X, pl.DataFrame):
            feat_names = X.columns
            arr_X = X.to_numpy().astype(np.float64)
        else:
            arr_X = np.asarray(X, dtype=np.float64)
            feat_names = feature_names or [f"x{i+1}" for i in range(arr_X.shape[1])]

        n, p = arr_X.shape
        if p < 2:
            return MulticollinearityReport(
                vif_scores={feat_names[0]: 1.0},
                multicollinear_features=[],
                has_high_multicollinearity=False,
                interpretation="Single predictor; VIF = 1.0 (No multicollinearity possible).",
            )

        vif_dict = {}
        high_vif_features = []

        for i in range(p):
            y_i = arr_X[:, i]
            X_other = np.delete(arr_X, i, axis=1)

            # Fit auxiliary OLS regression of X_i on all other features
            aux_fit = self.ols_engine.fit(y_i, X_other)
            r2_i = aux_fit.diagnostics.r_squared

            # VIF = 1 / (1 - R_i^2)
            vif_val = float(1.0 / (1.0 - r2_i)) if r2_i < 0.9999 else 10000.0
            vif_dict[feat_names[i]] = vif_val

            if vif_val > 10.0:
                high_vif_features.append(feat_names[i])

        has_high_vif = len(high_vif_features) > 0
        interp = (
            f"MULTICOLLINEARITY WARNING: Features {high_vif_features} exceed VIF threshold of 10.0! "
            f"Consider removing or combining collinear predictors."
            if has_high_vif
            else f"No severe multicollinearity detected. All feature VIF scores <= 10.0."
        )

        return MulticollinearityReport(
            vif_scores=vif_dict,
            multicollinear_features=high_vif_features,
            has_high_multicollinearity=has_high_vif,
            interpretation=interp,
        )

    def fit(
        self,
        y: pl.Series | np.ndarray | list[float],
        X: pl.DataFrame | np.ndarray | list[list[float]],
        feature_names: list[str] | None = None,
        alpha: float = 0.05,
    ) -> MultipleRegressionResult:
        """Fit Multiple Linear Regression, performing OLS diagnostics and VIF calculation."""
        ols_res = self.ols_engine.fit(y, X, feature_names=feature_names, alpha=alpha)
        vif_res = self.calculate_vif(X, feature_names=feature_names)

        return MultipleRegressionResult(
            ols_result=ols_res,
            multicollinearity=vif_res,
        )
