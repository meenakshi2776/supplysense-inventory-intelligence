"""Clean raw transactions and build weekly demand.

Every rule records how many rows it touched, so the data-quality page and docs report real counts.
"""

import numpy as np
import pandas as pd

from src.preprocessing.categories import categorise

PRODUCT_CODE = r"^\d{5}[A-Z]{0,2}$"


def week_ending(dates: pd.Series) -> pd.Series:
    """Closing Sunday of the week each date falls in."""
    day = pd.to_datetime(dates).dt.normalize()
    return day + pd.to_timedelta(6 - day.dt.weekday, unit="D")


def same_week_cancellations(orders: pd.DataFrame, cancellations: pd.DataFrame) -> pd.Index:
    """Orders fully cancelled by the same customer in the same week.

    Restricting the match to one week matters: dropping an order because it was cancelled three
    weeks later would let future information into that week's demand figure.
    """
    keys = ["customer_id", "sku", "week", "size"]
    bought = orders.dropna(subset=["customer_id"]).assign(size=lambda d: d["quantity"])
    bought = bought.sort_values("timestamp").assign(n=lambda d: d.groupby(keys).cumcount())
    undone = cancellations.dropna(subset=["customer_id"]).assign(size=lambda d: -d["quantity"])
    undone = undone.sort_values("timestamp").assign(n=lambda d: d.groupby(keys).cumcount())
    matched = bought.reset_index().merge(undone[[*keys, "n", "timestamp"]], on=[*keys, "n"], suffixes=("", "_cancel"))
    return pd.Index(matched.loc[matched["timestamp_cancel"] >= matched["timestamp"], "index"])


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Split raw rows into demand orders and stock adjustments, logging each step."""
    log = [{"step": "Raw rows", "rows": len(raw), "note": "Source rows across both years"}]

    def record(step: str, rows: int, note: str) -> None:
        log.append({"step": step, "rows": int(rows), "note": note})

    record(
        "Missing description",
        raw["description"].isna().sum(),
        "Kept if other fields are valid; name filled from the product's most common description",
    )
    record("Missing customer ID", raw["customer_id"].isna().sum(), "Kept; customer is not used for demand")

    data = raw.drop_duplicates()
    record(
        "Exact duplicate rows removed",
        len(raw) - len(data),
        "Mostly 1-9 Dec 2010, which appears in both yearly sheets of the source",
    )

    is_product = data["sku"].str.match(PRODUCT_CODE).fillna(False).astype(bool)
    record("Non-product codes removed", (~is_product).sum(), "Postage, fees, manual entries, gift vouchers and samples")
    data = data[is_product].copy()
    data["week"] = week_ending(data["timestamp"])

    cancelled = data["invoice"].str.upper().str.startswith("C")
    adjustment = ~cancelled & (data["price"] <= 0) & data["customer_id"].isna()
    order = ~cancelled & (data["price"] > 0) & (data["quantity"] > 0)
    record(
        "Stock adjustments set aside",
        adjustment.sum(),
        "Zero-price rows with no customer: write-offs, counts and corrections",
    )
    record("Cancellation rows", cancelled.sum(), "Not demand; used only to find orders cancelled in the same week")
    record(
        "Other unusable rows removed",
        (~(cancelled | adjustment | order)).sum(),
        "Free items to customers and zero or negative values",
    )

    orders = data[order]
    reversed_orders = same_week_cancellations(orders, data[cancelled])
    record(
        "Orders cancelled in the same week removed",
        len(reversed_orders),
        "Includes two mistaken orders of 80,995 and 74,215 units",
    )
    orders = orders.drop(index=reversed_orders)
    record("Order lines used as demand", len(orders), "Final demand rows")
    return orders, data[adjustment], log


ADJUSTMENT_REASONS = [
    (
        "Damaged or unsaleable",
        r"damag|smash|crush|broke|wet|mould|faulty|unsale|thrown|destroy|discolou?r|rust|crack|dirty|smudge|torn|burst",
    ),
    ("Lost or missing", r"lost|missing|mia|gone|\bcan't find|not found"),
    ("Count correction", r"check|count|found|adjust|incorrect|wrong|error|mix|code|barcode|reverse|\?"),
    ("Channel transfer", r"dotcom|ebay|amazon|sold as|website|fba"),
]


def adjustment_reason(note: object) -> str:
    text = "" if pd.isna(note) else str(note).lower()
    for reason, pattern in ADJUSTMENT_REASONS:
        if pd.Series([text]).str.contains(pattern, regex=True).iloc[0]:
            return reason
    return "No reason recorded"


def product_master(orders: pd.DataFrame) -> pd.DataFrame:
    """One row per product with its most frequent name and a derived category."""
    names = (
        orders.dropna(subset=["description"])
        .groupby(["sku", "description"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["sku", "n", "description"], ascending=[True, False, True])
        .drop_duplicates("sku")[["sku", "description"]]
    )
    names["category"] = names["description"].map(categorise)
    return names


def daily_sales(orders: pd.DataFrame) -> pd.DataFrame:
    frame = orders.assign(date=orders["timestamp"].dt.normalize(), revenue=orders["quantity"] * orders["price"])
    daily = frame.groupby(["sku", "date"], as_index=False).agg(
        units=("quantity", "sum"),
        revenue=("revenue", "sum"),
        orders=("invoice", "nunique"),
        largest_order=("quantity", "max"),
    )
    return daily


def select_products(daily: pd.DataFrame, train_end: pd.Timestamp, first_week: pd.Timestamp, rules: dict) -> list[str]:
    """Pick regularly traded products using training weeks only, to avoid survivorship leakage."""
    train = daily.assign(week=week_ending(daily["date"]))
    train = train[(train["week"] >= first_week) & (train["week"] <= train_end)]
    recent_start = train_end - pd.Timedelta(weeks=rules["recent_weeks"] - 1)
    stats = train.groupby("sku").agg(active_weeks=("week", "nunique"), revenue=("revenue", "sum"))
    recent = train[train["week"] >= recent_start].groupby("sku")["week"].nunique()
    stats["recent_active_weeks"] = recent.reindex(stats.index).fillna(0)
    eligible = stats[
        (stats["active_weeks"] >= rules["min_active_weeks"])
        & (stats["recent_active_weeks"] >= rules["min_recent_active_weeks"])
    ]
    return sorted(eligible.sort_values("revenue", ascending=False).head(rules["max_products"]).index)


def weekly_panel(
    daily: pd.DataFrame, skus: list[str], first_week: pd.Timestamp, last_week: pd.Timestamp
) -> pd.DataFrame:
    """Dense product-week table: weeks without sales are true zeros."""
    subset = daily[daily["sku"].isin(skus)].assign(week=lambda d: week_ending(d["date"]))
    weekly = subset.groupby(["sku", "week"]).agg(
        units=("units", "sum"),
        revenue=("revenue", "sum"),
        orders=("orders", "sum"),
        largest_order=("largest_order", "max"),
    )
    index = pd.MultiIndex.from_product(
        [skus, pd.date_range(first_week, last_week, freq="W-SUN")], names=["sku", "week"]
    )
    panel = weekly.reindex(index, fill_value=0.0).reset_index()
    panel["price"] = np.where(panel["units"] > 0, panel["revenue"] / panel["units"].where(panel["units"] > 0), np.nan)
    panel["price"] = panel.groupby("sku")["price"].ffill()
    return panel
