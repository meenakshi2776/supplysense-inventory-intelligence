import pandas as pd
import pytest

from src.data.validation import DataQualityError, check_sales_schema, check_weekly_panel
from src.preprocessing.categories import categorise
from src.preprocessing.sales import (
    adjustment_reason,
    clean_transactions,
    daily_sales,
    select_products,
    week_ending,
    weekly_panel,
)


def test_week_ending_is_the_closing_sunday():
    dates = pd.Series(pd.to_datetime(["2011-01-03 00:00", "2011-01-09 23:59", "2011-01-10 00:00"]))
    assert week_ending(dates).dt.strftime("%Y-%m-%d").tolist() == ["2011-01-09", "2011-01-09", "2011-01-16"]


def test_cleaning_keeps_only_real_demand(raw_sales):
    orders, adjustments, log = clean_transactions(raw_sales)
    assert sorted(orders["invoice"]) == ["1", "4", "8"]
    assert adjustments["quantity"].tolist() == [-30]
    counts = {row["step"]: row["rows"] for row in log}
    assert counts["Exact duplicate rows removed"] == 1
    assert counts["Orders cancelled in the same week removed"] == 1


def test_later_cancellation_does_not_rewrite_the_past(raw_sales):
    """An order cancelled the week after must stay, or the panel would contain hindsight."""
    orders, _, _ = clean_transactions(raw_sales)
    assert 40 in orders["quantity"].tolist()


def test_cancellation_row_counts_add_up(raw_sales):
    _, _, log = clean_transactions(raw_sales)
    rows = {row["step"]: row["rows"] for row in log}
    removed = [
        name
        for name in rows
        if name not in ("Raw rows", "Missing description", "Missing customer ID", "Order lines used as demand")
    ]
    assert rows["Raw rows"] - sum(rows[name] for name in removed) == rows["Order lines used as demand"]


def test_weekly_panel_fills_missing_weeks_with_zero(raw_sales):
    orders, _, _ = clean_transactions(raw_sales)
    panel = weekly_panel(daily_sales(orders), ["10001"], pd.Timestamp("2011-01-09"), pd.Timestamp("2011-01-23"))
    assert panel["units"].tolist() == [45, 0, 0]
    assert panel["price"].tolist() == [2, 2, 2]
    assert len(check_weekly_panel(panel)) == 6


def test_product_selection_ignores_sales_after_training():
    weeks = pd.date_range("2010-01-03", periods=60, freq="W-SUN")
    steady = pd.DataFrame({"sku": "A", "date": weeks, "revenue": 1.0})
    late_star = pd.DataFrame({"sku": "B", "date": weeks[40:], "revenue": 1000.0})
    rules = {"min_active_weeks": 20, "recent_weeks": 13, "min_recent_active_weeks": 6, "max_products": 10}
    assert select_products(pd.concat([steady, late_star]), weeks[41], weeks[0], rules) == ["A"]


@pytest.mark.parametrize(
    "name, category",
    [
        ("RED CHRISTMAS CARD", "Christmas"),
        ("JUMBO BAG RED RETROSPOT", "Bags & Travel"),
        ("RED MUG", "Kitchen & Dining"),
        ("SOMBRERO", "Other"),
    ],
)
def test_categories(name, category):
    assert categorise(name) == category


@pytest.mark.parametrize(
    "note, reason",
    [
        ("wet damaged", "Damaged or unsaleable"),
        ("lost in space", "Lost or missing"),
        ("check", "Count correction"),
        ("sold as set on dotcom", "Channel transfer"),
        (pd.NA, "No reason recorded"),
    ],
)
def test_adjustment_reasons(note, reason):
    assert adjustment_reason(note) == reason


def test_validation_rejects_bad_data(raw_sales, panel):
    with pytest.raises(DataQualityError, match="missing columns"):
        check_sales_schema(raw_sales.drop(columns="price"))
    broken = panel.copy()
    broken.loc[0, "units"] = -1
    with pytest.raises(DataQualityError, match="never negative"):
        check_weekly_panel(broken)
