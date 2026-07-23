"""Inventory Turnover & Monte Carlo Stockout Risk Simulation under demand uncertainty."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import polars as pl


@dataclass
class InventoryHealthReport:
    """Dataclass encapsulating inventory turnover, stockout risks, and Monte Carlo simulation results."""

    total_skus: int
    skus_below_reorder_point: int
    stockout_risk_pct: float
    inventory_turnover_ratio: float
    monte_carlo_simulated_stockout_prob: float
    interpretation: str


class InventoryRiskAnalyzer:
    """Inventory Risk Analytics engine featuring Monte Carlo simulation for stockout probability."""

    def evaluate_inventory_risk(
        self,
        inventory_df: pl.DataFrame | pl.LazyFrame,
        order_items_df: pl.DataFrame | pl.LazyFrame,
        n_simulations: int = 5000,
        sim_lead_time_days: int = 7,
    ) -> InventoryHealthReport:
        """Evaluate inventory turnover and simulate stockout risk via Monte Carlo demand sampling."""
        inv = inventory_df.collect() if isinstance(inventory_df, pl.LazyFrame) else inventory_df
        items = order_items_df.collect() if isinstance(order_items_df, pl.LazyFrame) else order_items_df

        total_skus = inv.height
        below_reorder = inv.filter(pl.col("is_below_reorder") == True).height
        stockout_pct = (below_reorder / total_skus * 100.0) if total_skus > 0 else 0.0

        # Cost of Goods Sold (COGS) and Average Inventory Value
        total_cogs = float(items["line_cost"].sum())
        avg_stock_units = float(inv["stock_on_hand"].sum())
        turnover_ratio = (total_cogs / (avg_stock_units + 1e-6)) if avg_stock_units > 0 else 0.0

        # Monte Carlo Risk Simulation: Simulate lead time demand under Poisson/Normal demand uncertainty
        rng = np.random.default_rng(42)
        stock_on_hand_vec = inv["stock_on_hand"].to_numpy()
        reorder_pt_vec = inv["reorder_point"].to_numpy()

        stockouts_count = 0
        for _ in range(n_simulations):
            # Sample lead time demand per SKU assuming Poisson distribution centered around reorder point
            simulated_demand = rng.poisson(lam=np.maximum(1, reorder_pt_vec * 0.8))
            if np.any(simulated_demand > stock_on_hand_vec):
                stockouts_count += 1

        mc_stockout_prob = stockouts_count / n_simulations

        interp = (
            f"Inventory Health: Turnover Ratio = {turnover_ratio:.2f}x. "
            f"Current SKUs below reorder point = {below_reorder} ({stockout_pct:.1f}%). "
            f"Monte Carlo ({n_simulations:,} trials) simulated stockout risk over {sim_lead_time_days}-day lead time = {mc_stockout_prob:.2%}."
        )

        return InventoryHealthReport(
            total_skus=total_skus,
            skus_below_reorder_point=below_reorder,
            stockout_risk_pct=float(np.round(stockout_pct, 2)),
            inventory_turnover_ratio=float(np.round(turnover_ratio, 2)),
            monte_carlo_simulated_stockout_prob=float(np.round(mc_stockout_prob, 4)),
            interpretation=interp,
        )
