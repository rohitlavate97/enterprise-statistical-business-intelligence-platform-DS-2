"""Generator module for remaining supporting domain tables: Marketing Campaigns, Discounts, Returns, Inventory, Promotions."""

import datetime
from typing import Any
import numpy as np
import polars as pl
from core.generator.seed import SeededRNG


class AuxiliaryTableGenerator:
    """Generates synthetic auxiliary tables (Campaigns, Discounts, Returns, Inventory, Promotions)."""

    def __init__(self, rng: SeededRNG | None = None) -> None:
        self.rng = rng or SeededRNG(42)

    def generate_campaigns(self, n: int = 20) -> pl.DataFrame:
        """Generate Marketing Campaigns table."""
        rng = self.rng.rng
        campaign_ids = [f"CMP-{i:03d}" for i in range(1, n + 1)]
        channels = ["Social Media", "Email Marketing", "Search Engine Ads", "TV & Display", "Influencer"]
        targets = ["Consumer", "Corporate", "Small Business", "Enterprise", "All"]
        
        budgets = [float(np.round(rng.uniform(5000, 100000), 2)) for _ in range(n)]

        rows = []
        for i in range(n):
            rows.append(
                {
                    "campaign_id": campaign_ids[i],
                    "campaign_name": f"Campaign {i+1} - {rng.choice(channels)}",
                    "channel": rng.choice(channels),
                    "target_segment": rng.choice(targets),
                    "budget": budgets[i],
                    "status": rng.choice(["Completed", "Active", "Planned"], p=[0.7, 0.2, 0.1]),
                }
            )

        return pl.DataFrame(rows)

    def generate_discounts(self, n: int = 15) -> pl.DataFrame:
        """Generate Discounts table."""
        rng = self.rng.rng
        discount_ids = [f"DSC-{i:03d}" for i in range(1, n + 1)]
        categories = ["Electronics", "Beverages", "Apparel", "Home & Garden", "Beauty", "All"]
        
        pcts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

        rows = []
        for i in range(n):
            rows.append(
                {
                    "discount_id": discount_ids[i],
                    "discount_code": f"SAVE{int(rng.choice(pcts)*100)}_{i+1}",
                    "discount_pct": float(rng.choice(pcts)),
                    "eligible_category": rng.choice(categories),
                    "is_active": True,
                }
            )

        return pl.DataFrame(rows)

    def generate_returns(
        self, orders_df: pl.DataFrame, order_items_df: pl.DataFrame, return_rate: float = 0.05
    ) -> pl.DataFrame:
        """Generate Returns table linked to valid orders with realistic return reasons."""
        rng = self.rng.rng
        
        # Sample items to return
        items = order_items_df.to_dicts()
        n_returns = int(len(items) * return_rate)
        
        returned_items = rng.choice(items, size=n_returns, replace=False)
        reasons = ["Defective", "Wrong Size", "Changed Mind", "Item Not as Described", "Arrived Late"]
        reason_probs = [0.25, 0.30, 0.25, 0.10, 0.10]

        rows = []
        for i, item in enumerate(returned_items):
            rows.append(
                {
                    "return_id": f"RET-{i+1:07d}",
                    "order_id": item["order_id"],
                    "product_id": item["product_id"],
                    "reason": rng.choice(reasons, p=reason_probs),
                    "refund_amount": float(item["line_subtotal"]),
                    "is_restockable": rng.choice([True, False], p=[0.75, 0.25]),
                }
            )

        return pl.DataFrame(rows)

    def generate_inventory(
        self, stores_df: pl.DataFrame, products_df: pl.DataFrame
    ) -> pl.DataFrame:
        """Generate Inventory status table for every store-product pair."""
        rng = self.rng.rng
        store_ids = stores_df["store_id"].to_list()
        product_ids = products_df["product_id"].to_list()

        rows = []
        inv_counter = 1

        for store_id in store_ids:
            for prod_id in product_ids:
                stock = int(rng.integers(10, 500))
                reorder_pt = int(rng.integers(20, 80))
                reorder_qty = int(rng.integers(50, 200))
                
                rows.append(
                    {
                        "inventory_id": f"INV-{inv_counter:07d}",
                        "store_id": store_id,
                        "product_id": prod_id,
                        "stock_on_hand": stock,
                        "reorder_point": reorder_pt,
                        "reorder_quantity": reorder_qty,
                        "is_below_reorder": stock < reorder_pt,
                    }
                )
                inv_counter += 1

        return pl.DataFrame(rows)
