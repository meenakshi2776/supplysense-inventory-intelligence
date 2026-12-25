"""Smoke tests: every page must render on the committed data, and key controls must work."""

import pytest
from streamlit.testing.v1 import AppTest

from src.data.store import load_report, load_table

PAGES = [
    "overview",
    "risk",
    "anomalies",
    "forecasting",
    "reorder",
    "product",
    "suppliers",
    "performance",
    "methodology",
]


def open_page(name: str) -> AppTest:
    return AppTest.from_string(f"from app.views import {name}\n{name}.render()", default_timeout=60).run()


def test_entry_point_runs():
    page = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not page.exception and page.title[0].value == "Executive overview"


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(name):
    page = open_page(name)
    assert not page.exception and page.title


@pytest.mark.parametrize("name", ["forecasting", "risk", "reorder", "product"])
def test_search_without_a_match_shows_guidance(name):
    page = open_page(name)
    page.text_input[0].set_value("zzzz no such product").run()
    assert not page.exception and "No products match" in page.info[0].value


def test_reorder_reacts_to_service_level():
    page = open_page("reorder")
    before = page.metric[2].value
    page.slider(key="reorder_service").set_value(99).run()
    assert not page.exception and page.metric[2].value != before


@pytest.mark.parametrize("level", ["All products", "Category"])
def test_forecast_levels(level):
    page = open_page("forecasting")
    page.button_group(key="forecast_level").set_value(level).run()
    assert not page.exception


def test_missing_outputs_give_a_helpful_error():
    with pytest.raises(FileNotFoundError, match="run_pipeline"):
        load_table("not_a_table")


def test_committed_outputs_agree_with_each_other():
    products = set(load_table("products")["sku"])
    assert set(load_table("forecast_next")["sku"]) == products == set(load_table("stockout_current")["sku"])
    forecast = load_table("forecast_next")
    assert ((forecast["low"] <= forecast["forecast"]) & (forecast["forecast"] <= forecast["high"])).all()
    metrics = load_report("model_metrics")["stockout"]
    test = next(r for r in metrics["scores"] if r["model"] == metrics["selected"] and r["split"] == "test")
    assert test["recall"] == pytest.approx(test["tp"] / (test["tp"] + test["fn"]))
