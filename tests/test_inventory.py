import numpy as np
import pandas as pd
import pytest

from src.optimisation.backtest import replay
from src.optimisation.policy import explain, forecast_over_days, recommend, round_up_to_pack, safety_stock, z_score

SETTINGS = dict(service_level=0.95, review_days=7, cycle_cover_days=28, lead_sd_days=0.0, overstock_days=120)


def item(**changes):
    base = dict(sku="A", on_hand=50, on_order=0, lead_days=7, pack_size=12, weekly_error_rmse=0.0)
    return pd.DataFrame([{**base, **changes}])


def test_z_score_and_limits():
    assert z_score(0.95) == pytest.approx(1.645, abs=1e-3)
    with pytest.raises(ValueError):
        z_score(1.0)


def test_safety_stock_matches_hand_calculation():
    # sqrt(16 * 5^2 + 10^2 * 2^2) = sqrt(800)
    assert safety_stock(10, 5, 16, 2, 0.95) == pytest.approx(1.6449 * np.sqrt(800), rel=1e-3)


def test_forecast_over_partial_and_extended_weeks():
    weekly = np.array([[70, 140]])
    assert forecast_over_days(weekly, 7)[0] == pytest.approx(70)
    assert forecast_over_days(weekly, 10)[0] == pytest.approx(70 + 3 * 20)
    assert forecast_over_days(weekly, 21)[0] == pytest.approx(210 + 7 * 15)  # average carried forward


def test_reorder_when_position_is_below_the_reorder_point():
    # 10 a day: reorder point 140, target 140 + 280 = 420, gap 370, next full pack of 12 is 372
    row = recommend(item(), np.full((1, 4), 70.0), **SETTINGS).iloc[0]
    assert (row["reorder_point"], row["order_up_to"], row["suggested_quantity"]) == (140, 420, 372)
    assert row["days_remaining"] == pytest.approx(5)


def test_open_orders_prevent_double_ordering():
    row = recommend(item(on_order=200), np.full((1, 4), 70.0), **SETTINGS).iloc[0]
    assert not row["order_now"] and row["suggested_quantity"] == 0


def test_no_demand_means_no_order_and_is_flagged_as_overstock():
    row = recommend(item(), np.zeros((1, 4)), **SETTINGS).iloc[0]
    assert row["suggested_quantity"] == 0 and np.isinf(row["days_remaining"]) and row["overstocked"]
    assert "stock looks high" in explain(row, 0.95, 7)


def test_higher_service_level_never_lowers_stock():
    items, weekly = item(weekly_error_rmse=30.0), np.full((1, 4), 70.0)
    points = [
        recommend(items, weekly, **{**SETTINGS, "service_level": level})["reorder_point"].iloc[0]
        for level in (0.8, 0.9, 0.99)
    ]
    assert points == sorted(points) and points[0] < points[-1]


def test_missing_input_gives_a_clear_error():
    with pytest.raises(ValueError, match="pack_size"):
        recommend(item().drop(columns="pack_size"), np.ones((1, 4)), **SETTINGS)


def test_pack_rounding():
    assert round_up_to_pack([0, 1, 12, 13], 12).tolist() == [0, 12, 12, 24]


def test_replay_meets_all_demand_with_perfect_forecast_and_conserves_stock():
    demand = np.full((28, 1), 10.0)
    policy = dict(review_days=7, cycle_cover_days=14, lead_time_sd_days=0.0, service_level=0.95)
    forecasts = {week: np.full((1, 4), 70.0) for week in range(4)}
    result = replay(
        demand, forecasts, np.zeros(1), np.array([200.0]), np.array([7]), np.array([1]), np.zeros((4, 1)), policy
    )
    assert result["fill_rate"] == 1 and result["stockout_product_days"] == 0
    empty = replay(
        demand,
        {w: np.zeros((1, 4)) for w in range(4)},
        np.zeros(1),
        np.array([100.0]),
        np.array([7]),
        np.array([1]),
        np.zeros((4, 1)),
        policy,
    )
    assert empty["fill_rate"] == pytest.approx(100 / 280)
