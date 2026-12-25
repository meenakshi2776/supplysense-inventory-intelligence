import numpy as np
import pandas as pd
import pytest

from src.features.demand import FEATURES, origin_features, split_by_target_week, supervised_frame


def test_changing_the_future_does_not_change_any_feature(panel, categories):
    """The main leakage guard: scramble everything after the origin and compare."""
    origin = panel["week"].drop_duplicates().sort_values().iloc[70]
    altered = panel.copy()
    future = altered["week"] > origin
    for column in ("units", "revenue", "orders", "largest_order", "price"):
        altered.loc[future, column] = altered.loc[future, column] * 7 + 1000
    before, after = (supervised_frame(p, categories, [1, 2, 3, 4]) for p in (panel, altered))
    known = before["week"] <= origin
    pd.testing.assert_frame_equal(before.loc[known, FEATURES], after.loc[known, FEATURES])


def test_target_is_the_demand_at_the_horizon(panel, categories):
    data = supervised_frame(panel, categories, [3])
    row = data[(data["sku"] == "10001")].iloc[40]
    actual = panel[(panel["sku"] == "10001") & (panel["week"] == row["week"] + pd.Timedelta(weeks=3))]["units"].item()
    assert row["target"] == actual


def test_rolling_mean_includes_the_origin_week_and_not_other_products(panel):
    features = origin_features(panel)
    first = panel[panel["sku"] == "10001"]["units"].to_numpy()
    rows = features[features["sku"] == "10001"]
    assert rows["mean_4"].iloc[3] == pytest.approx(first[:4].mean())
    assert np.isnan(rows["mean_4"].iloc[2])


def test_last_year_feature(panel, categories):
    data = supervised_frame(panel, categories, [2])
    row = data[data["sku"] == "10000"].iloc[60]
    expected = panel[(panel["sku"] == "10000") & (panel["week"] == row["target_week"] - pd.Timedelta(weeks=52))][
        "units"
    ].item()
    assert row["last_year"] == expected


def test_split_is_chronological_without_overlap(panel, categories):
    data = supervised_frame(panel, categories, [1, 2, 3, 4])
    weeks = panel["week"].drop_duplicates().sort_values().tolist()
    data["split"] = split_by_target_week(data, weeks[10], weeks[50], weeks[70])
    train, validation, test = (data[data["split"] == s] for s in ("train", "validation", "test"))
    assert train["target_week"].max() < validation["target_week"].min()
    assert validation["target_week"].max() < test["target_week"].min()
    assert validation["week"].min() >= train["target_week"].max()
    assert test["week"].min() >= validation["target_week"].max()
