"""OLS Regression Engine with complete diagnostic suite (residuals, Durbin-Watson, heteroskedasticity)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl
from scipy import stats


@dataclass
class OLSDiagnostics:
    """Dataclass encapsulating comprehensive residual and diagnostic metrics for OLS regression."""

    r_squared: float
    adj_r_squared: float
    f_statistic: float
    f_pvalue: float
    durbin_watson: float  # Residual autocorrelation (ideal ~ 2.0)
    residual_skewness: float
    residual_kurtosis: float
    residual_normality_pvalue: float  # Jarque-Bera / Shapiro-Wilk
    is_residuals_normal: bool
    is_autocorrelated: bool
    breusch_pagan_pvalue: float  # Heteroskedasticity check
    is_homoscedastic: bool
    interpretation: str


@dataclass
class OLSRegressionResult:
    """Dataclass encapsulating OLS fitted parameters, coefficients, and diagnostics."""

    coefficients: dict[str, float]
    std_errors: dict[str, float]
    t_statistics: dict[str, float]
    p_values: dict[str, float]
    ci_lower: dict[str, float]
    ci_upper: dict[str, float]
    diagnostics: OLSDiagnostics
    residuals: list[float]
    fitted_values: list[float]


class OLSRegressionEngine:
    """Enterprise OLS Linear Regression engine enforcing complete residual diagnostic suite."""

    def fit(
        self,
        y: pl.Series | np.ndarray | list[float],
        X: pl.DataFrame | np.ndarray | list[list[float]],
        feature_names: list[str] | None = None,
        alpha: float = 0.05,
    ) -> OLSRegressionResult:
        """Fit OLS linear regression and perform full diagnostic suite."""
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
        if n <= p + 1:
            raise ValueError(f"OLS requires N > P + 1 observations; got N={n}, P={p}.")

        # Add constant (intercept) column
        X_design = np.column_stack([np.ones(n), arr_X])
        names = ["intercept"] + feat_names

        # Ordinary Least Squares closed-form solution: beta = (X^T X)^(-1) X^T y
        try:
            beta, residuals_sum, rank, s = np.linalg.lstsq(X_design, arr_y, rcond=None)
        except np.linalg.LinAlgError as err:
            raise ValueError(f"Matrix inversion failed due to singularity / exact multicollinearity: {err}")

        fitted = X_design @ beta
        residuals = arr_y - fitted

        # Degrees of freedom
        df_total = n - 1
        df_resid = n - (p + 1)
        df_model = p

        ss_total = float(np.sum((arr_y - np.mean(arr_y)) ** 2))
        ss_resid = float(np.sum(residuals**2))
        ss_model = ss_total - ss_resid

        r2 = float(ss_model / ss_total) if ss_total > 0 else 0.0
        adj_r2 = float(1.0 - (1.0 - r2) * (df_total / df_resid)) if df_resid > 0 else 0.0

        # F-statistic
        ms_model = ss_model / df_model if df_model > 0 else 0.0
        ms_resid = ss_resid / df_resid if df_resid > 0 else 1.0
        f_stat = float(ms_model / ms_resid) if ms_resid > 0 else 0.0
        f_pval = float(1.0 - stats.f.cdf(f_stat, df_model, df_resid))

        # Standard errors & t-statistics for coefficients
        cov_beta = ms_resid * np.linalg.pinv(X_design.T @ X_design)
        se_beta = np.sqrt(np.diagonal(cov_beta))
        t_stats = beta / se_beta
        p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df_resid))

        t_crit = stats.t.ppf(1.0 - alpha / 2.0, df_resid)
        ci_low = beta - t_crit * se_beta
        ci_high = beta + t_crit * se_beta

        # 1. Diagnostic: Durbin-Watson Autocorrelation Statistic
        dw_stat = float(np.sum(np.diff(residuals) ** 2) / ss_resid) if ss_resid > 0 else 2.0
        is_autocorrelated = dw_stat < 1.5 or dw_stat > 2.5

        # 2. Diagnostic: Normality of Residuals (Jarque-Bera)
        jb_stat, jb_pval = stats.jarque_bera(residuals)
        is_res_normal = float(jb_pval) >= alpha

        # 3. Diagnostic: Breusch-Pagan Heteroskedasticity approximation
        e2 = residuals**2
        aux_reg = np.linalg.lstsq(X_design, e2, rcond=None)[0]
        e2_fitted = X_design @ aux_reg
        aux_r2 = float(np.sum((e2_fitted - np.mean(e2)) ** 2) / np.sum((e2 - np.mean(e2)) ** 2))
        bp_stat = n * aux_r2
        bp_pval = float(1.0 - stats.chi2.cdf(bp_stat, df_model))
        is_homoscedastic = bp_pval >= alpha

        interp = (
            f"OLS Fit (R² = {r2:.4f}, Adj R² = {adj_r2:.4f}, F({df_model}, {df_resid}) = {f_stat:.2f}, p-val = {f_pval:.4e}). "
            f"Diagnostics: Durbin-Watson={dw_stat:.2f} ({'Autocorrelation Warning' if is_autocorrelated else 'No Autocorrelation'}), "
            f"Residual Normality p-val={jb_pval:.4f} ({'Normal' if is_res_normal else 'Non-Normal'}), "
            f"Heteroskedasticity p-val={bp_pval:.4f} ({'Homoscedastic' if is_homoscedastic else 'Heteroskedastic Warning'})."
        )

        diag = OLSDiagnostics(
            r_squared=r2,
            adj_r_squared=adj_r2,
            f_statistic=f_stat,
            f_pvalue=f_pval,
            durbin_watson=dw_stat,
            residual_skewness=float(stats.skew(residuals)),
            residual_kurtosis=float(stats.kurtosis(residuals)),
            residual_normality_pvalue=float(jb_pval),
            is_residuals_normal=is_res_normal,
            is_autocorrelated=is_autocorrelated,
            breusch_pagan_pvalue=bp_pval,
            is_homoscedastic=is_homoscedastic,
            interpretation=interp,
        )

        return OLSRegressionResult(
            coefficients=dict(zip(names, beta.tolist(), strict=False)),
            std_errors=dict(zip(names, se_beta.tolist(), strict=False)),
            t_statistics=dict(zip(names, t_stats.tolist(), strict=False)),
            p_values=dict(zip(names, p_vals.tolist(), strict=False)),
            ci_lower=dict(zip(names, ci_low.tolist(), strict=False)),
            ci_upper=dict(zip(names, ci_high.tolist(), strict=False)),
            diagnostics=diag,
            residuals=residuals.tolist(),
            fitted_values=fitted.tolist(),
        )
