"""Generator module for dimension tables: Customers, Products, Stores, Employees."""

import datetime
from typing import Any
import numpy as np
import polars as pl
from core.generator.seed import SeededRNG


class DimensionGenerator:
    """Generates synthetic dimension tables using Polars and seeded NumPy RNG."""

    def __init__(self, rng: SeededRNG | None = None) -> None:
        self.rng = rng or SeededRNG(42)

    def generate_customers(self, n: int = 10000) -> pl.DataFrame:
        """Generate Customer dimension table with realistic demographic distributions."""
        rng = self.rng.rng
        
        customer_ids = [f"CUST-{i:06d}" for i in range(1, n + 1)]
        regions = ["North", "South", "East", "West", "Central"]
        region_probs = [0.25, 0.20, 0.25, 0.20, 0.10]
        
        segments = ["Consumer", "Corporate", "Small Business", "Enterprise"]
        segment_probs = [0.55, 0.25, 0.15, 0.05]
        
        income_brackets = ["Low", "Medium", "High", "Very High"]
        income_probs = [0.20, 0.50, 0.20, 0.10]
        
        # Generate signup dates over 3 years (2021-2023)
        start_ts = datetime.datetime(2021, 1, 1).timestamp()
        end_ts = datetime.datetime(2023, 12, 31).timestamp()
        signup_timestamps = rng.uniform(start_ts, end_ts, size=n)
        signup_dates = [
            datetime.date.fromtimestamp(ts).isoformat() for ts in signup_timestamps
        ]

        ages = rng.integers(18, 75, size=n)
        churn_risk_scores = np.round(rng.beta(2, 5, size=n), 4)

        df = pl.DataFrame(
            {
                "customer_id": customer_ids,
                "region": rng.choice(regions, size=n, p=region_probs),
                "segment": rng.choice(segments, size=n, p=segment_probs),
                "income_bracket": rng.choice(income_brackets, size=n, p=income_probs),
                "age": ages,
                "signup_date": signup_dates,
                "churn_risk_score": churn_risk_scores,
            }
        )
        return df

    def generate_products(self, n: int = 500) -> pl.DataFrame:
        """Generate Product dimension table with realistic categories and price structures."""
        rng = self.rng.rng
        
        categories = {
            "Electronics": ["Laptops", "Smartphones", "Audio", "Accessories", "Wearables"],
            "Beverages": ["Cold Drinks", "Hot Drinks", "Juices", "Energy Drinks", "Water"],
            "Apparel": ["Men's Wear", "Women's Wear", "Footwear", "Kids Wear", "Sportswear"],
            "Home & Garden": ["Furniture", "Decor", "Kitchenware", "Bedding", "Lighting"],
            "Beauty": ["Skincare", "Haircare", "Makeup", "Fragrance", "Personal Care"],
        }
        
        product_ids = [f"PROD-{i:04d}" for i in range(1, n + 1)]
        cat_keys = list(categories.keys())
        
        assigned_cats = rng.choice(cat_keys, size=n)
        assigned_subcats = [
            rng.choice(categories[cat]) for cat in assigned_cats
        ]
        
        # Base prices depend on category
        cat_base_prices = {
            "Electronics": (50.0, 1500.0),
            "Beverages": (1.5, 15.0),
            "Apparel": (15.0, 200.0),
            "Home & Garden": (20.0, 600.0),
            "Beauty": (10.0, 150.0),
        }
        
        unit_prices = []
        cost_prices = []
        
        for cat in assigned_cats:
            min_p, max_p = cat_base_prices[cat]
            price = np.round(rng.uniform(min_p, max_p), 2)
            # Cost price with realistic margin between 30% and 60%
            margin = rng.uniform(0.30, 0.60)
            cost = np.round(price * (1.0 - margin), 2)
            unit_prices.append(price)
            cost_prices.append(cost)

        df = pl.DataFrame(
            {
                "product_id": product_ids,
                "category": assigned_cats,
                "sub_category": assigned_subcats,
                "unit_price": unit_prices,
                "cost_price": cost_prices,
                "is_active": rng.choice([True, False], size=n, p=[0.95, 0.05]),
            }
        )
        return df

    def generate_stores(self, n: int = 50) -> pl.DataFrame:
        """Generate Store dimension table with geographical and store-type metadata."""
        rng = self.rng.rng
        
        store_ids = [f"STR-{i:03d}" for i in range(1, n + 1)]
        regions = ["North", "South", "East", "West", "Central"]
        store_types = ["Flagship", "Standard", "Express", "Kiosk"]
        type_probs = [0.15, 0.50, 0.25, 0.10]
        
        sqft_ranges = {
            "Flagship": (25000, 50000),
            "Standard": (10000, 25000),
            "Express": (3000, 10000),
            "Kiosk": (500, 3000),
        }
        
        assigned_regions = rng.choice(regions, size=n)
        assigned_types = rng.choice(store_types, size=n, p=type_probs)
        
        sqfts = []
        rents = []
        for st in assigned_types:
            min_s, max_s = sqft_ranges[st]
            sqft = int(rng.integers(min_s, max_s))
            rent = np.round(sqft * rng.uniform(1.5, 4.0), 2)
            sqfts.append(sqft)
            rents.append(rent)

        df = pl.DataFrame(
            {
                "store_id": store_ids,
                "region": assigned_regions,
                "store_type": assigned_types,
                "sqft": sqfts,
                "monthly_rent": rents,
                "is_open": rng.choice([True, False], size=n, p=[0.96, 0.04]),
            }
        )
        return df

    def generate_employees(self, stores_df: pl.DataFrame, n: int = 500) -> pl.DataFrame:
        """Generate Employee dimension table linked to valid store IDs."""
        rng = self.rng.rng
        store_ids = stores_df["store_id"].to_list()
        
        employee_ids = [f"EMP-{i:04d}" for i in range(1, n + 1)]
        roles = ["Manager", "Assistant Manager", "Sales Associate", "Cashier", "Inventory Lead"]
        role_probs = [0.10, 0.15, 0.45, 0.20, 0.10]
        
        assigned_stores = rng.choice(store_ids, size=n)
        assigned_roles = rng.choice(roles, size=n, p=role_probs)
        
        salary_ranges = {
            "Manager": (65000, 95000),
            "Assistant Manager": (48000, 64000),
            "Sales Associate": (30000, 42000),
            "Cashier": (28000, 36000),
            "Inventory Lead": (35000, 48000),
        }
        
        salaries = [
            float(np.round(rng.uniform(*salary_ranges[role]), 2)) for role in assigned_roles
        ]

        df = pl.DataFrame(
            {
                "employee_id": employee_ids,
                "store_id": assigned_stores,
                "role": assigned_roles,
                "base_salary": salaries,
                "tenure_years": np.round(rng.exponential(scale=2.5, size=n), 1),
            }
        )
        return df
