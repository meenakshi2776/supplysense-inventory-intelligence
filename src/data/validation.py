"""Data-quality checks run on every pipeline build. A failed check stops the build."""

import pandas as pd


class DataQualityError(ValueError):
    pass


def check_sales_schema(raw: pd.DataFrame) -> None:
    expected = {"invoice", "sku", "description", "quantity", "timestamp", "price", "customer_id", "country"}
    missing = expected - set(raw.columns)
    if missing:
        raise DataQualityError(f"Sales data is missing columns: {sorted(missing)}")
    if not pd.api.types.is_datetime64_any_dtype(raw["timestamp"]):
        raise DataQualityError("Sales timestamps were not parsed as dates")


def check_weekly_panel(panel: pd.DataFrame) -> list[dict]:
    weeks = panel["week"].drop_duplicates().sort_values()
    checks = {
        "One row per product and week": not panel.duplicated(["sku", "week"]).any(),
        "Every product covers every week": panel.groupby("sku").size().nunique() == 1,
        "Weeks are consecutive Sundays": bool(
            (weeks.diff().dropna() == pd.Timedelta(weeks=1)).all() and (weeks.dt.weekday == 6).all()
        ),
        "Units are present and never negative": bool(panel["units"].notna().all() and (panel["units"] >= 0).all()),
        "Revenue is zero exactly when units are zero": bool(((panel["revenue"] > 0) == (panel["units"] > 0)).all()),
        "Largest order never exceeds weekly units": bool((panel["largest_order"] <= panel["units"]).all()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise DataQualityError(f"Weekly panel failed: {failed}")
    return [{"check": name, "passed": True} for name in checks]


def check_inventory(inventory: pd.DataFrame) -> list[dict]:
    checks = {
        "Simulated stock is never negative": bool((inventory["on_hand"] >= 0).all()),
        "Simulated records carry the synthetic label": bool((inventory["data_origin"] == "synthetic").all()),
        "Lost units occur only in weeks with stockout days": bool(
            ((inventory["lost_units"] > 0) == (inventory["stockout_days"] > 0)).all()
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise DataQualityError(f"Inventory data failed: {failed}")
    return [{"check": name, "passed": True} for name in checks]
