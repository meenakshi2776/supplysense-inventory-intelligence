"""Step 1: raw downloads -> clean weekly demand, stock adjustments, supplier records and synthetic stock."""

import _path  # noqa: F401
import pandas as pd

from src.analytics.suppliers import clean_deliveries, scorecard
from src.data.download import fetch
from src.data.loaders import read_sales, read_supplier
from src.data.simulate_inventory import simulate_inventory
from src.data.store import save_report, save_table
from src.data.validation import check_inventory, check_sales_schema, check_weekly_panel
from src.preprocessing.sales import (
    adjustment_reason,
    clean_transactions,
    daily_sales,
    product_master,
    select_products,
    weekly_panel,
)
from src.settings import load_config


def main() -> None:
    config = load_config()
    calendar = {key: pd.Timestamp(value) for key, value in config["calendar"].items()}

    raw = read_sales(fetch("sales"))
    check_sales_schema(raw)
    orders, adjustments, log = clean_transactions(raw)
    products = product_master(orders)
    daily = daily_sales(orders)
    skus = select_products(daily, calendar["train_end"], calendar["first_week"], config["product_selection"])
    panel = weekly_panel(daily, skus, calendar["first_week"], calendar["last_week"])
    checks = check_weekly_panel(panel)

    modelled = products[products["sku"].isin(skus)]
    modelled_daily = daily[daily["sku"].isin(skus)]
    in_calendar = daily[daily["date"] <= calendar["last_week"]]
    totals = (
        in_calendar.merge(products[["sku", "category"]], on="sku")
        .groupby(["date", "category"], as_index=False)[["units", "revenue"]]
        .sum()
    )

    inventory, parameters = simulate_inventory(
        daily, skus, calendar["last_week"], config["inventory_simulation"], config["seed"]
    )
    checks += check_inventory(inventory)

    adjustments = adjustments.assign(
        date=adjustments["timestamp"].dt.normalize(),
        reason=adjustments["description"].map(adjustment_reason),
        note=adjustments["description"],
    )
    adjustments = adjustments.drop(columns="description").merge(products, on="sku", how="left")
    adjustments = adjustments[["date", "sku", "description", "category", "quantity", "reason", "note"]]

    deliveries, supplier_log = clean_deliveries(read_supplier(fetch("supplier")))
    scores = scorecard(deliveries, config["supplier"])

    for name, table in {
        "products": modelled,
        "sales_daily": modelled_daily,
        "sales_weekly": panel,
        "category_daily": totals,
        "stock_adjustments": adjustments,
        "supplier_deliveries": deliveries,
        "supplier_scorecard": scores,
        "synthetic_inventory_weekly": inventory,
        "synthetic_parameters": parameters,
    }.items():
        save_table(name, table)

    save_report(
        "data_quality",
        {
            "sales_period": [raw["timestamp"].min(), raw["timestamp"].max()],
            "cleaning_log": log,
            "supplier_log": supplier_log,
            "checks": checks,
            "products_in_source": int(products["sku"].nunique()),
            "products_modelled": len(skus),
            "revenue_share_modelled": float(modelled_daily["revenue"].sum() / daily["revenue"].sum()),
            "zero_week_share": float((panel["units"] == 0).mean()),
            "simulated_fill_rate": float(
                1 - inventory["lost_units"].sum() / panel.loc[panel["week"].isin(inventory["week"]), "units"].sum()
            ),
        },
    )
    print(
        f"Built data for {len(skus)} products over {panel['week'].nunique()} weeks; {len(checks)} quality checks passed"
    )


if __name__ == "__main__":
    main()
