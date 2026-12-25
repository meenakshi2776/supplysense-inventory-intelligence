import pandas as pd
import pytest

from src.analytics.suppliers import clean_deliveries, scorecard
from src.anomaly_detection.detect import detect, flag_adjustments, flagged_events, weekly_signals


def test_planted_spike_is_flagged_and_explained(panel, config):
    settings = config["anomaly"]
    altered = panel.copy()
    row = altered.index[(altered["sku"] == "10002") & (altered["week"] == "2011-05-15")][0]
    altered.loc[row, ["units", "revenue", "orders", "largest_order"]] = [3000, 6000, 3, 2700]
    events = flagged_events(detect(altered, settings, pd.Timestamp("2011-03-27"), 0), settings)
    hit = events[(events["sku"] == "10002") & (events["week"] == "2011-05-15")].iloc[0]
    assert hit["kind"] == "Bulk order"
    assert "3,000 units" in hit["reason"] and "90%" in hit["reason"]


def test_signals_exclude_the_judged_week(panel, config):
    altered = panel.copy()
    week = panel["week"].max()
    altered.loc[altered["week"] == week, "units"] = 99_999
    before, after = (weekly_signals(p, config["anomaly"]) for p in (panel, altered))
    judged = before["week"] == week
    assert (before.loc[judged, "typical_units"] == after.loc[judged, "typical_units"]).all()


def test_christmas_closure_is_not_an_anomaly(panel, config):
    closure = panel.assign(units=panel["units"].where(panel["week"] != "2011-01-02", 0))
    assert (
        not detect(closure, config["anomaly"], pd.Timestamp("2011-03-27"), 0)
        .query("week == '2011-01-02'")["flagged"]
        .any()
    )


def test_large_write_off_is_flagged():
    rows = pd.DataFrame({"sku": ["A"] * 5, "quantity": [-5, -6, -4, -900, 50]})
    result = flag_adjustments(rows, pd.Series({"A": 100.0}))
    assert len(result) == 4  # additions are not write-offs
    assert result.query("unusual")["units_removed"].tolist() == [900]


@pytest.fixture
def raw_deliveries():
    base = dict(country="X", inco_term="EXW", shipment_mode="Air", product_group="ARV", quantity=1, value_usd=1.0)
    rows = [
        dict(
            base, vendor="Good", fulfil_via="Direct Drop", po_sent="1/1/10", scheduled="1-Mar-10", delivered="1-Mar-10"
        )
        for _ in range(20)
    ]
    rows += [
        dict(
            base, vendor="Late", fulfil_via="Direct Drop", po_sent="1/1/10", scheduled="1-Mar-10", delivered="1-May-10"
        )
        for _ in range(20)
    ]
    rows += [
        dict(
            base,
            vendor="Tiny",
            fulfil_via="Direct Drop",
            po_sent="Date Not Captured",
            scheduled="1-Mar-10",
            delivered="1-Mar-10",
        )
    ]
    rows += [
        dict(
            base,
            vendor="Warehouse",
            fulfil_via="From RDC",
            po_sent="N/A - From RDC",
            scheduled="1-Mar-10",
            delivered="1-Mar-10",
        )
    ]
    return pd.DataFrame(rows)


def test_supplier_scorecard(raw_deliveries, config):
    deliveries, _ = clean_deliveries(raw_deliveries)
    scores = scorecard(deliveries, config["supplier"]).set_index("vendor")
    assert "Warehouse" not in scores.index
    assert scores.loc["Good", "on_time_rate"] == 1 and scores.loc["Late", "on_time_rate"] == 0
    assert scores.loc["Good", "reliability_score"] > scores.loc["Late", "reliability_score"]
    assert scores.loc["Late", "average_days_late_when_late"] == 61
    assert scores.loc["Tiny", "risk"] == "Too few deliveries"
    assert scores.loc["Good", "on_time_low"] < 1  # 20 perfect deliveries are not proof of perfection
