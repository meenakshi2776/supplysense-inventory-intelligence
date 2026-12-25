"""Generate SYNTHETIC stock records on top of real demand.

The retailer's data has no stock levels, purchase orders or lead times. This module replays real
daily sales against a simple, imperfect planner so that stockout modelling and reorder logic can be
demonstrated. Demand is real; every stock, order and lead-time figure is simulated.
"""

import numpy as np
import pandas as pd


def simulate_inventory(
    daily: pd.DataFrame, skus: list[str], end: pd.Timestamp, settings: dict, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return weekly closing stock per product and the per-product planning parameters."""
    rng = np.random.default_rng(seed)
    n = len(skus)
    start = pd.Timestamp(settings["start"])
    history = settings["planner_history_days"]
    dates = pd.date_range(start - pd.Timedelta(days=history), end, freq="D")
    demand = (
        daily[daily["sku"].isin(skus)]
        .pivot_table(index="date", columns="sku", values="units", aggfunc="sum")
        .reindex(index=dates, columns=skus)
        .fillna(0)
        .to_numpy()
    )

    lead = rng.choice(settings["planned_lead_days"], size=n, p=settings["planned_lead_probabilities"])
    pack = rng.choice(settings["pack_sizes"], size=n)
    buffer = rng.uniform(*settings["planner_buffer_range"], size=n)
    cover_weeks = rng.uniform(*settings["planner_cover_weeks_range"], size=n)
    parameters = pd.DataFrame({"sku": skus, "planned_lead_days": lead, "pack_size": pack, "data_origin": "synthetic"})

    horizon = len(dates) + 120
    arriving = np.zeros((horizon, n))  # by actual arrival day
    planned = np.zeros((horizon, n))  # by promised arrival day; this is what a planner would see
    opening_rate = demand[:history].mean(axis=0)
    on_hand = np.ceil(opening_rate * (lead + 7 + 7 * cover_weeks * rng.uniform(0.3, 1.0, n)))
    on_order = np.zeros(n)

    records = []
    lost_week, out_days, received_week = np.zeros(n), np.zeros(n), np.zeros(n)
    for day in range(history, len(dates)):
        received = arriving[day]
        on_hand = on_hand + received
        on_order = on_order - received
        received_week += received
        wanted = demand[day]
        served = np.minimum(on_hand, wanted)
        lost = wanted - served
        on_hand = on_hand - served
        lost_week += lost
        out_days += lost > 0

        if dates[day].weekday() == settings["review_weekday"]:
            rate = demand[day - history : day].mean(axis=0)  # days before today only
            reorder_at = rate * (lead + 7) * (1 + buffer)
            position = on_hand + on_order
            size = np.ceil(rate * 7 * cover_weeks / pack) * pack
            size = np.where((position <= reorder_at) & (rate > 0), np.maximum(size, pack), 0)
            late = np.where(
                rng.random(n) < settings["delay_probability"],
                np.ceil(rng.exponential(settings["mean_delay_days"], n)),
                0,
            ).clip(max=30)
            for i in np.flatnonzero(size):
                arriving[day + int(lead[i] + late[i]), i] += size[i]
                planned[day + int(lead[i]), i] += size[i]
            on_order = on_order + size

        if dates[day].weekday() == 6:
            due = planned[day + 1 : day + 29] > 0
            next_due = np.where(due.any(axis=0), due.argmax(axis=0) + 1, 99)
            records.append(
                pd.DataFrame(
                    {
                        "sku": skus,
                        "week": dates[day],
                        "on_hand": on_hand,
                        "on_order": on_order,
                        "days_to_next_receipt": next_due,
                        "received": received_week,
                        "lost_units": lost_week,
                        "stockout_days": out_days,
                    }
                )
            )
            lost_week, out_days, received_week = np.zeros(n), np.zeros(n), np.zeros(n)
    inventory = pd.concat(records, ignore_index=True)
    inventory["data_origin"] = "synthetic"
    return inventory, parameters
