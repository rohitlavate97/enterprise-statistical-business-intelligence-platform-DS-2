"""Price Sensitivity & Price Elasticity of Demand Engine using log-log regression curves."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from statistics.regression.ols import OLSRegressionEngine


@dataclass
class PriceElasticityResult:
    """Dataclass encapsulating price elasticity of demand coefficient and pricing recommendation."""

    product_category: str
    price_elasticity: float
    is_elastic: bool
    r_squared: float
    p_value: float
    interpretation: str
    pricing_recommendation: str


class PriceSensitivityAnalyzer:
    """Calculates price elasticity of demand using log-log OLS regression: ln(Quantity) = a + beta * ln(Price)."""

    def __init__(self) -> None:
        self.ols_engine = OLSRegressionEngine()

    def analyze_price_elasticity(
        self,
        prices: pl.Series | np.ndarray | list[float],
        quantities: pl.Series | np.ndarray | list[float],
        category_name: str = "All Products",
    ) -> PriceElasticityResult:
        """Estimate price elasticity of demand coefficient beta via log-log linear model."""
        arr_p = np.asarray(prices if not isinstance(prices, pl.Series) else prices.to_numpy(), dtype=np.float64)
        arr_q = np.asarray(quantities if not isinstance(quantities, pl.Series) else quantities.to_numpy(), dtype=np.float64)

        mask = (arr_p > 0) & (arr_q > 0)
        clean_p = arr_p[mask]
        clean_q = arr_q[mask]

        if len(clean_p) < 5:
            raise ValueError("Price sensitivity analysis requires at least 5 non-zero price/quantity pairs.")

        log_p = np.log(clean_p)
        log_q = np.log(clean_q)

        ols_res = self.ols_engine.fit(y=log_q, X=log_p, feature_names=["ln_price"])

        elasticity = ols_res.coefficients["ln_price"]
        p_val = ols_res.p_values["ln_price"]
        r2 = ols_res.diagnostics.r_squared

        is_elastic = abs(elasticity) > 1.0

        if is_elastic:
            interp_type = "ELASTIC (High Sensitivity)"
            rec = "Price decreases will increase total revenue; avoid price hikes."
        else:
            interp_type = "INELASTIC (Low Sensitivity)"
            rec = "Price increases can boost total revenue without severe volume loss."

        interp = (
            f"Category '{category_name}': Price Elasticity coefficient e = {elasticity:.4f} ({interp_type}). "
            f"Log-log R² = {r2:.4f}, p-val = {p_val:.4e}."
        )

        return PriceElasticityResult(
            product_category=category_name,
            price_elasticity=float(np.round(elasticity, 4)),
            is_elastic=is_elastic,
            r_squared=float(np.round(r2, 4)),
            p_value=float(p_val),
            interpretation=interp,
            pricing_recommendation=rec,
        )
