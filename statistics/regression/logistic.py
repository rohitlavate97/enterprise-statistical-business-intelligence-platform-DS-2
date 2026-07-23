"""Binary Logistic Regression module with Odds Ratios, McFadden's Pseudo-R2, and classification metrics."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import optimize, stats


@dataclass
class LogisticRegressionResult:
    """Dataclass encapsulating fitted logistic regression parameters, odds ratios, and pseudo-R2."""

    coefficients: dict[str, float]
    odds_ratios: dict[str, float]
    std_errors: dict[str, float]
    z_statistics: dict[str, float]
    p_values: dict[str, float]
    log_likelihood: float
    mcfadden_pseudo_r2: float
    accuracy: float
    precision: float
    recall: float
    interpretation: str


class LogisticRegressionEngine:
    """Binary Logistic Regression engine for probability estimation and churn classification."""

    def fit(
        self,
        y: pl.Series | np.ndarray | list[int],
        X: pl.DataFrame | np.ndarray | list[list[float]],
        feature_names: list[str] | None = None,
        max_iter: int = 100,
    ) -> LogisticRegressionResult:
        """Fit binary logistic regression model using maximum likelihood optimization."""
        arr_y = np.asarray(y if not isinstance(y, pl.Series) else y.to_numpy(), dtype=np.float64)

        if isinstance(X, pl.DataFrame):
            feat_names = X.columns
            arr_X = X.to_numpy().astype(np.float64)
        else:
            arr_X = np.asarray(X, dtype=np.float64)
            if arr_X.ndim == 1:
                arr_X = arr_X.reshape(-1, 1)
            feat_names = feature_names or [f"x{i+1}" for i in range(arr_X.shape[1])]

        n, p = arr_X.shape
        X_design = np.column_stack([np.ones(n), arr_X])
        names = ["intercept"] + feat_names

        # Negative log-likelihood objective function
        def neg_log_likelihood(beta: np.ndarray) -> float:
            logits = X_design @ beta
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            # Binary cross entropy
            eps = 1e-12
            loss = -np.sum(arr_y * np.log(probs + eps) + (1.0 - arr_y) * np.log(1.0 - probs + eps))
            return float(loss)

        # Gradient
        def gradient(beta: np.ndarray) -> np.ndarray:
            logits = X_design @ beta
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            return X_design.T @ (probs - arr_y)

        # Initial weights
        init_beta = np.zeros(p + 1)
        opt_res = optimize.minimize(
            neg_log_likelihood, init_beta, jac=gradient, method="BFGS", options={"maxiter": max_iter}
        )

        beta_hat = opt_res.x
        ll_model = -opt_res.fun

        # Null model log-likelihood (intercept only)
        p_null = np.mean(arr_y)
        eps = 1e-12
        ll_null = float(np.sum(arr_y * np.log(p_null + eps) + (1.0 - arr_y) * np.log(1.0 - p_null + eps)))

        # McFadden's Pseudo-R2: 1 - (ll_model / ll_null)
        pseudo_r2 = float(1.0 - (ll_model / ll_null)) if ll_null != 0 else 0.0

        # Calculate Hessian for Standard Errors: H = X^T W X
        logits = X_design @ beta_hat
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        W = probs * (1.0 - probs)
        Hessian = X_design.T @ (W[:, np.newaxis] * X_design)

        try:
            cov_matrix = np.linalg.inv(Hessian)
            se = np.sqrt(np.diagonal(cov_matrix))
        except np.linalg.LinAlgError:
            se = np.ones_like(beta_hat) * np.nan

        z_stats = beta_hat / se
        p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
        odds_ratios = np.exp(beta_hat)

        # Classification metrics (threshold = 0.5)
        preds = (probs >= 0.5).astype(int)
        tp = np.sum((preds == 1) & (arr_y == 1))
        fp = np.sum((preds == 1) & (arr_y == 0))
        fn = np.sum((preds == 0) & (arr_y == 1))
        tn = np.sum((preds == 0) & (arr_y == 0))

        accuracy = float((tp + tn) / n)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        interp = (
            f"Logistic Regression Fit (McFadden Pseudo-R² = {pseudo_r2:.4f}, Accuracy = {accuracy:.2%}, "
            f"Precision = {precision:.2%}, Recall = {recall:.2%}). "
            f"Log-Likelihood = {ll_model:.2f} vs Null = {ll_null:.2f}."
        )

        return LogisticRegressionResult(
            coefficients=dict(zip(names, beta_hat.tolist(), strict=False)),
            odds_ratios=dict(zip(names, odds_ratios.tolist(), strict=False)),
            std_errors=dict(zip(names, se.tolist(), strict=False)),
            z_statistics=dict(zip(names, z_stats.tolist(), strict=False)),
            p_values=dict(zip(names, p_vals.tolist(), strict=False)),
            log_likelihood=ll_model,
            mcfadden_pseudo_r2=pseudo_r2,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            interpretation=interp,
        )
