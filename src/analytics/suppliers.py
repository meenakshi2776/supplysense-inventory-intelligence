"""Supplier delivery analysis on real USAID SCMS records.

Only direct-drop lines are scored. Lines shipped from the regional distribution centre record the
warehouse, not the manufacturer, so they say nothing about a supplier.
"""

import numpy as np
import pandas as pd


def clean_deliveries(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    log = [{"step": "Raw delivery lines", "rows": len(raw), "note": "2006-2015"}]
    data = raw.copy()
    data["scheduled"] = pd.to_datetime(data["scheduled"], format="%d-%b-%y", errors="coerce")
    data["delivered"] = pd.to_datetime(data["delivered"], format="%d-%b-%y", errors="coerce")
    data["po_sent"] = pd.to_datetime(data["po_sent"], format="%m/%d/%y", errors="coerce")
    data["vendor"] = data["vendor"].str.strip().str.replace(r"\s+", " ", regex=True)
    data["shipment_mode"] = data["shipment_mode"].fillna("Not recorded")
    from_warehouse = data["fulfil_via"].eq("From RDC")
    log.append(
        {
            "step": "Warehouse-shipped lines set aside",
            "rows": int(from_warehouse.sum()),
            "note": "Vendor is the distribution centre, not a manufacturer",
        }
    )
    data = data[~from_warehouse].copy()
    log.append(
        {
            "step": "Purchase-order date missing",
            "rows": int(data["po_sent"].isna().sum()),
            "note": "On-time measures kept; lead time left blank",
        }
    )
    data["days_late"] = (data["delivered"] - data["scheduled"]).dt.days
    data["lead_days"] = (data["delivered"] - data["po_sent"]).dt.days
    impossible = data["lead_days"] <= 0
    log.append(
        {
            "step": "Delivery on or before order date",
            "rows": int(impossible.sum()),
            "note": "Treated as recording errors; lead time left blank",
        }
    )
    data.loc[impossible, "lead_days"] = np.nan
    log.append(
        {"step": "Direct supplier lines analysed", "rows": len(data), "note": f"{data['vendor'].nunique()} vendors"}
    )
    return data.reset_index(drop=True), log


def scorecard(deliveries: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Score vendors from 0 to 100.

    score = 100 * (w1 * on-time rate + w2 * (1 - p90 lateness / 60 days) + w3 * (1 - lead-time CV)),
    with each component limited to 0-1. The weights are a judgement and are set in the config file.
    """
    tolerance = settings["late_tolerance_days"]
    data = deliveries.assign(late=deliveries["days_late"] > tolerance)
    table = (
        data.groupby("vendor")
        .agg(
            deliveries=("days_late", "size"),
            on_time_rate=("late", lambda v: 1 - v.mean()),
            average_days_late_when_late=("days_late", lambda v: v[v > tolerance].mean()),
            p90_days_late=("days_late", lambda v: max(v.quantile(0.9), 0)),
            average_lead_days=("lead_days", "mean"),
            median_lead_days=("lead_days", "median"),
            lead_day_sd=("lead_days", "std"),
            lead_records=("lead_days", "count"),
            value_usd=("value_usd", "sum"),
            first_delivery=("delivered", "min"),
            last_delivery=("delivered", "max"),
        )
        .reset_index()
    )
    table["lead_time_cv"] = table["lead_day_sd"] / table["average_lead_days"]
    n, p, z = table["deliveries"], table["on_time_rate"], 1.96
    # Wilson interval: honest about how little a few dozen deliveries can tell us.
    centre, half = (
        (p + z**2 / (2 * n)) / (1 + z**2 / n),
        z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n),
    )
    table["on_time_low"], table["on_time_high"] = (centre - half).clip(0, 1), (centre + half).clip(0, 1)

    weights = settings["weights"]
    lateness = 1 - (table["p90_days_late"] / 60).clip(0, 1)
    consistency = 1 - table["lead_time_cv"].clip(0, 1)
    # Vendors without usable lead times are scored on the other two parts, reweighted.
    known = consistency.notna() & (table["lead_records"] >= 10)
    total = (
        weights["on_time"] * p
        + weights["lateness"] * lateness
        + weights["lead_time_consistency"] * consistency.where(known, 0)
    )
    scale = weights["on_time"] + weights["lateness"] + np.where(known, weights["lead_time_consistency"], 0)
    table["reliability_score"] = 100 * total / scale
    table["enough_data"] = n >= settings["min_deliveries"]
    bands = settings["risk_bands"]
    table["risk"] = np.select(
        [
            ~table["enough_data"],
            table["reliability_score"] < bands["high"],
            table["reliability_score"] < bands["medium"],
        ],
        ["Too few deliveries", "High", "Medium"],
        "Low",
    )
    return table.sort_values("deliveries", ascending=False).reset_index(drop=True)
