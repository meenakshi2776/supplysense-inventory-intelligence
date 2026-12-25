"""Inventory formulas. Pure functions with no file access, shared by the pipeline and the app.

Policy: periodic review, order up to a target level.

    protection period P  = lead time L + review period R             (days)
    daily forecast    d  = mean forecast demand per day over P
    safety stock      SS = z * sqrt(P * s_d^2 + d^2 * s_L^2)
    reorder point     ROP = d * P + SS
    order-up-to       S  = ROP + d * C                               (C = cycle cover days)
    order quantity    Q  = S - position, rounded up to a pack, if position <= ROP, else 0

s_d is the RMSE of past forecast errors scaled to one day, not the raw spread of demand: safety stock
should cover what the forecast missed. s_L is the lead-time standard deviation.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd


def z_score(service_level: float) -> float:
    if not 0.5 <= service_level < 1:
        raise ValueError("Service level must be at least 0.5 and below 1")
    return NormalDist().inv_cdf(service_level)


def safety_stock(daily_demand, daily_error_sd, protection_days, lead_sd_days, service_level: float):
    variance = np.asarray(protection_days, float) * np.square(daily_error_sd) + np.square(
        np.asarray(daily_demand, float) * lead_sd_days
    )
    return z_score(service_level) * np.sqrt(variance)


def forecast_over_days(weekly_forecast: np.ndarray, days) -> np.ndarray:
    """Demand over the next `days` days from weekly forecasts (products x weeks).

    Past the last forecast week the average weekly forecast is carried forward.
    """
    weekly = np.asarray(weekly_forecast, float)
    days = np.broadcast_to(np.asarray(days, float), weekly.shape[0])
    total = np.zeros(weekly.shape[0])
    for week in range(weekly.shape[1]):
        total += weekly[:, week] / 7 * np.clip(days - 7 * week, 0, 7)
    return total + weekly.mean(axis=1) / 7 * np.clip(days - 7 * weekly.shape[1], 0, None)


def round_up_to_pack(quantity, pack):
    return np.ceil(np.asarray(quantity, float) / pack) * pack


def recommend(
    items: pd.DataFrame,
    weekly_forecast: np.ndarray,
    service_level: float,
    review_days: int,
    cycle_cover_days: int,
    lead_sd_days: float,
    overstock_days: int,
) -> pd.DataFrame:
    """Add reorder point, safety stock, order quantity and cover to one row per product.

    `items` needs: on_hand, on_order, lead_days, pack_size, weekly_error_rmse.
    """
    needed = {"on_hand", "on_order", "lead_days", "pack_size", "weekly_error_rmse"}
    if missing := needed - set(items.columns):
        raise ValueError(f"Missing columns for recommendation: {sorted(missing)}")
    out = items.copy()
    protection = out["lead_days"].to_numpy(float) + review_days
    demand_protection = forecast_over_days(weekly_forecast, protection)
    daily = demand_protection / protection
    cycle = np.asarray(weekly_forecast, float).mean(axis=1) / 7 * cycle_cover_days
    error_sd = out["weekly_error_rmse"].to_numpy(float) / np.sqrt(7)

    out["daily_forecast"] = daily
    out["safety_stock"] = np.ceil(safety_stock(daily, error_sd, protection, lead_sd_days, service_level))
    out["reorder_point"] = np.ceil(demand_protection + out["safety_stock"])
    out["order_up_to"] = np.ceil(out["reorder_point"] + cycle)
    position = out["on_hand"] + out["on_order"]
    out["position"] = position
    out["order_now"] = position <= out["reorder_point"]
    out["suggested_quantity"] = np.where(
        out["order_now"], round_up_to_pack((out["order_up_to"] - position).clip(lower=0), out["pack_size"]), 0
    )
    long_run = np.asarray(weekly_forecast, float).mean(axis=1) / 7
    with np.errstate(divide="ignore", invalid="ignore"):
        out["days_remaining"] = np.where(long_run > 0, out["on_hand"] / long_run, np.inf)
        out["position_days"] = np.where(long_run > 0, position / long_run, np.inf)
    out["overstock_units"] = np.floor((position - long_run * overstock_days).clip(lower=0))
    out["overstocked"] = (out["position_days"] > overstock_days) & (position > 0)
    return out


def explain(row: pd.Series, service_level: float, review_days: int) -> str:
    """Plain-language reason for a recommendation."""
    protection = int(row["lead_days"] + review_days)
    need = row["daily_forecast"] * protection
    base = (
        f"Forecast demand is {need:,.0f} units over the next {protection} days ({int(row['lead_days'])}-day lead time plus "
        f"{review_days}-day review). Adding {row['safety_stock']:,.0f} units of safety stock for a {service_level:.0%} "
        f"cycle service level gives a reorder point of {row['reorder_point']:,.0f}."
    )
    held = f"Stock on hand and on order is {row['position']:,.0f}"
    if row["suggested_quantity"] > 0:
        return f"{base} {held}, at or below that point, so the suggestion is to order {row['suggested_quantity']:,.0f} (packs of {int(row['pack_size'])})."
    if row["overstocked"]:
        return f"{base} {held}, about {min(row['position_days'], 9999):,.0f} days of forecast demand, so no order is needed and stock looks high."
    return f"{base} {held}, above that point, so no order is needed yet."
