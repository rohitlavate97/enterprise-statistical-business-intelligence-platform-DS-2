"""Generator module for calendar tables: Holiday Calendar, Daily Weather, Seasonal Trends."""

import datetime
from typing import Any
import numpy as np
import polars as pl
from core.generator.seed import SeededRNG


class CalendarGenerator:
    """Generates synthetic holiday calendar and weather time series tables with realistic seasonality."""

    def __init__(self, rng: SeededRNG | None = None) -> None:
        self.rng = rng or SeededRNG(42)

    def generate_date_range(self, start_date: str = "2023-01-01", end_date: str = "2024-12-31") -> list[datetime.date]:
        """Generate contiguous list of dates between start_date and end_date inclusive."""
        start = datetime.date.fromisoformat(start_date)
        end = datetime.date.fromisoformat(end_date)
        num_days = (end - start).days + 1
        return [start + datetime.timedelta(days=i) for i in range(num_days)]

    def generate_holidays(self, dates: list[datetime.date]) -> pl.DataFrame:
        """Generate Holiday Calendar table flagging major national and promotional holidays."""
        holiday_records = []
        
        for d in dates:
            month = d.month
            day = d.day
            weekday = d.weekday() # 0 = Monday, 6 = Sunday
            
            is_holiday = False
            holiday_name = None
            is_promo_event = False
            promo_name = None

            # New Year's Day
            if month == 1 and day == 1:
                is_holiday = True
                holiday_name = "New Year's Day"
                is_promo_event = True
                promo_name = "New Year Clearance"
            # Valentine's Day
            elif month == 2 and day == 14:
                is_holiday = True
                holiday_name = "Valentine's Day"
                is_promo_event = True
                promo_name = "Valentine Special"
            # Memorial Day (last Monday in May)
            elif month == 5 and weekday == 0 and day >= 25:
                is_holiday = True
                holiday_name = "Memorial Day"
                is_promo_event = True
                promo_name = "Memorial Day Sale"
            # Independence Day
            elif month == 7 and day == 4:
                is_holiday = True
                holiday_name = "Independence Day"
                is_promo_event = True
                promo_name = "4th of July Fest"
            # Labor Day (first Monday in September)
            elif month == 9 and weekday == 0 and day <= 7:
                is_holiday = True
                holiday_name = "Labor Day"
                is_promo_event = True
                promo_name = "Labor Day Blowout"
            # Black Friday (fourth Friday in November)
            elif month == 11 and weekday == 4 and 22 <= day <= 28:
                is_holiday = True
                holiday_name = "Black Friday"
                is_promo_event = True
                promo_name = "Black Friday Madness"
            # Christmas
            elif month == 12 and day == 25:
                is_holiday = True
                holiday_name = "Christmas Day"
                is_promo_event = True
                promo_name = "Holiday Cheer Sale"

            holiday_records.append(
                {
                    "date": d.isoformat(),
                    "year": d.year,
                    "month": d.month,
                    "day": d.day,
                    "day_of_week": d.strftime("%A"),
                    "is_weekend": weekday in (5, 6),
                    "is_holiday": is_holiday,
                    "holiday_name": holiday_name,
                    "is_promo_event": is_promo_event,
                    "promo_name": promo_name,
                }
            )

        return pl.DataFrame(holiday_records)

    def generate_weather(self, dates: list[datetime.date], regions: list[str]) -> pl.DataFrame:
        """Generate Daily Weather table per region with engineered sinusoidal temperature seasonality."""
        rng = self.rng.rng
        weather_records = []
        
        region_base_temps = {
            "North": 50.0,
            "South": 70.0,
            "East": 58.0,
            "West": 65.0,
            "Central": 55.0,
        }

        for region in regions:
            base_temp = region_base_temps.get(region, 60.0)
            
            for i, d in enumerate(dates):
                # Sinusoidal annual temperature curve (peak in July day ~200, trough in Jan day ~20)
                day_of_year = d.timetuple().tm_yday
                seasonal_wave = 25.0 * np.sin(2 * np.pi * (day_of_year - 105) / 365.25)
                daily_noise = rng.normal(0, 5.0)
                temp_f = float(np.round(base_temp + seasonal_wave + daily_noise, 1))

                # Rain/snow probability
                precip_prob = 0.20 if temp_f > 32 else 0.15
                is_precip = rng.random() < precip_prob
                precip_inches = float(np.round(rng.exponential(0.3), 2)) if is_precip else 0.0

                if is_precip:
                    condition = "Snow" if temp_f <= 32 else "Rain"
                elif temp_f > 85:
                    condition = "Hot & Sunny"
                else:
                    condition = rng.choice(["Clear", "Partly Cloudy", "Overcast"], p=[0.5, 0.3, 0.2])

                weather_records.append(
                    {
                        "date": d.isoformat(),
                        "region": region,
                        "temperature_f": temp_f,
                        "precipitation_inches": precip_inches,
                        "condition": condition,
                    }
                )

        return pl.DataFrame(weather_records)
