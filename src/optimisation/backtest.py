"""Replay the test period to compare reorder policies on identical demand and delivery delays.

Demand is real. Opening stock, lead times and delays are simulated, so results compare the policies
with each other; they are not an estimate of savings.
"""

import numpy as np
import pandas as pd

from src.optimisation.policy import forecast_over_days, safety_stock


def replay(
    demand: np.ndarray,
    forecasts: dict[int, np.ndarray],
    error_rmse: np.ndarray,
    on_hand: np.ndarray,
    lead: np.ndarray,
    pack: np.ndarray,
    delays: np.ndarray,
    policy: dict,
    start_weekday: int = 0,
) -> dict:
    """Run one policy day by day. `forecasts[week]` is products x horizons made before that week."""
    days, n = demand.shape
    stock, on_order = on_hand.astype(float).copy(), np.zeros(n)
    arrivals = np.zeros((days + 90, n))
    lost_total, stock_sum, stockout_days, ordered = 0.0, 0.0, 0, 0.0
    for day in range(days):
        stock += arrivals[day]
        on_order -= arrivals[day]
        if (day + start_weekday) % 7 == 0:  # order on Monday morning using Sunday's forecast
            forecast = forecasts[day // 7]
            protection = lead + policy["review_days"]
            need = forecast_over_days(forecast, protection)
            daily = need / protection
            buffer = safety_stock(
                daily, error_rmse / np.sqrt(7), protection, policy["lead_time_sd_days"], policy["service_level"]
            )
            reorder_point = need + buffer
            target = reorder_point + forecast.mean(axis=1) / 7 * policy["cycle_cover_days"]
            position = stock + on_order
            quantity = np.where(position <= reorder_point, np.ceil((target - position).clip(0) / pack) * pack, 0)
            for i in np.flatnonzero(quantity):
                arrivals[day + int(lead[i] + delays[day // 7, i]), i] += quantity[i]
            on_order += quantity
            ordered += quantity.sum()
        served = np.minimum(stock, demand[day])
        lost = demand[day] - served
        stock -= served
        lost_total += lost.sum()
        stockout_days += int((lost > 0).sum())
        stock_sum += stock.sum()
    return {
        "fill_rate": float(1 - lost_total / demand.sum()),
        "stockout_product_days": stockout_days,
        "average_stock_units": float(stock_sum / days),
        "units_ordered": float(ordered),
    }


def compare_policies(
    daily: pd.DataFrame,
    predictions: pd.DataFrame,
    inventory: pd.DataFrame,
    parameters: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    methods: list[str],
    policy: dict,
    simulation: dict,
    seed: int,
) -> pd.DataFrame:
    """Compare forecasting methods inside the same reorder policy over the test period.

    Error sizes for safety stock come from validation predictions only.
    """
    skus = parameters["sku"].tolist()
    dates = pd.date_range(start + pd.Timedelta(days=1), end, freq="D")
    demand = (
        daily[daily["sku"].isin(skus)]
        .pivot_table(index="date", columns="sku", values="units", aggfunc="sum")
        .reindex(index=dates, columns=skus)
        .fillna(0)
        .to_numpy()
    )
    opening = inventory[inventory["week"] == start].set_index("sku").loc[skus]
    # Units already on order at the start are treated as on hand so that both policies begin equal.
    on_hand = (opening["on_hand"] + opening["on_order"]).to_numpy()
    rng = np.random.default_rng(seed + 1)
    weeks = len(dates) // 7
    delays = np.where(
        rng.random((weeks, len(skus))) < simulation["delay_probability"],
        np.ceil(rng.exponential(simulation["mean_delay_days"], (weeks, len(skus)))),
        0,
    ).clip(max=30)
    rows = []
    for method in methods:
        chosen = predictions[predictions["model"] == method]
        validation = chosen[chosen["split"] == "validation"]
        rmse = (
            ((validation["predicted"] - validation["target"]) ** 2)
            .groupby(validation["sku"])
            .mean()
            .pow(0.5)
            .reindex(skus)
            .to_numpy()
        )
        test = chosen[chosen["split"] == "test"]
        forecasts = {}
        for number in range(weeks):
            table = (
                test[test["week"] == start + pd.Timedelta(weeks=number)]
                .pivot(index="sku", columns="horizon", values="predicted")
                .reindex(skus)
            )
            # Late origins have fewer scored horizons; carry the last available one forward.
            forecasts[number] = table.reindex(columns=[1, 2, 3, 4]).ffill(axis=1).to_numpy()
        result = replay(
            demand,
            forecasts,
            rmse,
            on_hand,
            parameters["planned_lead_days"].to_numpy(),
            parameters["pack_size"].to_numpy(),
            delays,
            policy,
        )
        rows.append({"forecast_method": method, **result})
    return pd.DataFrame(rows)
