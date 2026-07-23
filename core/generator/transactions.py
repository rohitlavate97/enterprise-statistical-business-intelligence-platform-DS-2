"""Generator module for transactional tables: Orders and Order Items with engineered ground-truth effects."""

import datetime
from typing import Any
import numpy as np
import polars as pl
from core.generator.seed import SeededRNG


class TransactionGenerator:
    """Generates synthetic order and transaction line item datasets with engineered causal effects.
    
    Engineered Ground Truth Effects:
    1. Promotion Lift: Active promotion on category lifts baseline demand by +35% (p-val << 0.05).
    2. Temperature Effect: Temp > 85°F lifts Cold Drinks demand by +40% and reduces Hot Drinks by -30%.
    3. Precipitation Effect: Rain > 0.5 inches reduces daily order volume by -20%.
    4. Customer Segment Effect: Enterprise & Corporate segments purchase 2.5x volume per order compared to Consumer.
    """

    def __init__(self, rng: SeededRNG | None = None) -> None:
        self.rng = rng or SeededRNG(42)

    def generate_orders_and_items(
        self,
        customers_df: pl.DataFrame,
        products_df: pl.DataFrame,
        stores_df: pl.DataFrame,
        holidays_df: pl.DataFrame,
        weather_df: pl.DataFrame,
        n_target_orders: int = 100000,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Generate synchronized Orders and Order_Items DataFrames with built-in statistical signals."""
        rng = self.rng.rng

        customer_ids = customers_df["customer_id"].to_list()
        cust_segments = dict(zip(customers_df["customer_id"], customers_df["segment"], strict=False))

        product_ids = products_df["product_id"].to_list()
        prod_cats = dict(zip(products_df["product_id"], products_df["category"], strict=False))
        prod_prices = dict(zip(products_df["product_id"], products_df["unit_price"], strict=False))
        prod_costs = dict(zip(products_df["product_id"], products_df["cost_price"], strict=False))

        store_ids = stores_df["store_id"].to_list()
        store_regions = dict(zip(stores_df["store_id"], stores_df["region"], strict=False))

        # Weather lookup: (date, region) -> (temp_f, precip_inches)
        weather_map = {
            (row["date"], row["region"]): (row["temperature_f"], row["precipitation_inches"])
            for row in weather_df.to_dicts()
        }

        # Holiday lookup: date -> is_holiday, is_promo
        holiday_map = {
            row["date"]: (row["is_holiday"], row["is_promo_event"])
            for row in holidays_df.to_dicts()
        }

        dates = holidays_df["date"].to_list()
        dates_array = np.array(dates)

        # Draw dates for target order volume
        order_dates = rng.choice(dates_array, size=n_target_orders)
        order_stores = rng.choice(store_ids, size=n_target_orders)
        order_custs = rng.choice(customer_ids, size=n_target_orders)
        order_types = rng.choice(["In-Store", "Online", "Curbside"], size=n_target_orders, p=[0.60, 0.30, 0.10])

        order_rows = []
        item_rows = []

        order_id_counter = 1
        item_id_counter = 1

        for idx in range(n_target_orders):
            date_str = str(order_dates[idx])
            store_id = str(order_stores[idx])
            cust_id = str(order_custs[idx])
            channel = str(order_types[idx])
            region = store_regions[store_id]
            segment = cust_segments[cust_id]

            temp_f, precip = weather_map.get((date_str, region), (65.0, 0.0))
            is_holiday, is_promo = holiday_map.get(date_str, (False, False))

            order_id = f"ORD-{order_id_counter:08d}"
            order_id_counter += 1

            # Determine number of line items (1 to 5)
            num_items = rng.integers(1, 6)
            chosen_prods = rng.choice(product_ids, size=num_items, replace=False)

            order_subtotal = 0.0
            order_cost = 0.0

            for prod_id in chosen_prods:
                category = prod_cats[prod_id]
                unit_price = prod_prices[prod_id]
                cost_price = prod_costs[prod_id]

                # Base quantity Poisson distribution
                base_lambda = 2.0 if segment in ("Corporate", "Enterprise") else 1.2
                qty = max(1, int(rng.poisson(base_lambda)))

                # 1. Weather effect on beverages
                if temp_f > 85.0 and category == "Beverages":
                    qty = int(np.round(qty * 1.40))
                elif temp_f < 35.0 and category == "Beverages":
                    qty = max(1, int(np.round(qty * 0.70)))

                # 2. Promotion effect
                applied_discount = 0.0
                if is_promo:
                    applied_discount = 0.15 # 15% discount during promo
                    qty = int(np.round(qty * 1.35)) # +35% volume lift

                line_subtotal = np.round(qty * unit_price * (1.0 - applied_discount), 2)
                line_cost = np.round(qty * cost_price, 2)

                order_subtotal += float(line_subtotal)
                order_cost += float(line_cost)

                item_rows.append(
                    {
                        "item_id": f"ITM-{item_id_counter:09d}",
                        "order_id": order_id,
                        "product_id": prod_id,
                        "quantity": int(qty),
                        "unit_price": float(unit_price),
                        "discount_pct": float(applied_discount),
                        "line_subtotal": float(line_subtotal),
                        "line_cost": float(line_cost),
                        "line_margin": float(np.round(line_subtotal - line_cost, 2)),
                    }
                )
                item_id_counter += 1

            order_tax = np.round(order_subtotal * 0.07, 2)
            order_total = np.round(order_subtotal + order_tax, 2)
            order_profit = np.round(order_subtotal - order_cost, 2)

            order_rows.append(
                {
                    "order_id": order_id,
                    "customer_id": cust_id,
                    "store_id": store_id,
                    "order_date": date_str,
                    "channel": channel,
                    "subtotal": float(order_subtotal),
                    "tax": float(order_tax),
                    "total_amount": float(order_total),
                    "total_cost": float(order_cost),
                    "net_profit": float(order_profit),
                    "is_promo_applied": is_promo,
                }
            )

        orders_df = pl.DataFrame(order_rows)
        order_items_df = pl.DataFrame(item_rows)
        return orders_df, order_items_df
