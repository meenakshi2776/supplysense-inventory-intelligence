import numpy as np
import pandas as pd
import pytest

from src.classification import stockout
from src.data.simulate_inventory import simulate_inventory
from src.data.validation import check_inventory
from src.features.demand import origin_features, supervised_frame
from src.forecasting.intervals import apply_interval, fit_interval
from src.forecasting.metrics import forecast_metrics
from src.forecasting.models import build_candidates
from src.forecasting.train import select_model


def test_metrics_on_known_values():
    result = forecast_metrics([10, 0, 30], [12, 3, 25])
    assert result["mae"] == pytest.approx(10 / 3)
    assert result["wape"] == pytest.approx(0.25)
    assert result["bias"] == pytest.approx(0)
    with pytest.raises(ValueError):
        forecast_metrics([], [])


def test_selection_rejects_biased_models():
    scores = pd.DataFrame(
        {
            "model": ["accurate but biased", "balanced", "poor"],
            "wape": [0.5, 0.6, 0.8],
            "bias": [-0.35, -0.04, 0.0],
            "split": "validation",
            "horizon": "all",
        }
    )
    assert select_model(scores, 0.10) == "balanced"
    assert select_model(scores.iloc[:1], 0.10) == "accurate but biased"


def test_every_candidate_predicts_finite_nonnegative_values(panel, categories, config):
    data = supervised_frame(panel, categories, [1, 2]).query("week >= '2010-06-13'")
    train, new = data[data["target"].notna()], data[data["target"].isna()]
    settings = {**config["forecasting"], "random_forest": {"n_estimators": 5}, "xgboost": {"n_estimators": 10}}
    for name, model in build_candidates(settings, 0).items():
        predicted = model.fit(train).predict(new)
        assert len(predicted) == len(new) and np.isfinite(predicted).all() and (predicted >= 0).all(), name


def test_training_is_reproducible(panel, categories, config):
    data = supervised_frame(panel, categories, [1]).query("week >= '2010-06-13' and target.notna()")
    runs = [build_candidates(config["forecasting"], 42)["XGBoost (Tweedie)"].fit(data).predict(data) for _ in range(2)]
    np.testing.assert_array_equal(*runs)


def test_interval_covers_about_the_requested_share():
    rng = np.random.default_rng(0)
    predicted = rng.uniform(5, 200, 20_000)
    actual = predicted + rng.normal(0, 1, 20_000) * (predicted + 1) ** 0.7
    low, high = apply_interval(predicted, fit_interval(actual, predicted, 0.1, 0.9, 1.4))
    assert ((actual >= low) & (actual <= high)).mean() == pytest.approx(0.8, abs=0.02)
    assert (low >= 0).all()


@pytest.fixture(scope="module")
def simulated(config):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2009-12-07", "2011-08-28", freq="D")
    skus = [f"2000{i}" for i in range(6)]
    daily = pd.concat(
        [pd.DataFrame({"sku": s, "date": dates, "units": rng.poisson(8, len(dates)).astype(float)}) for s in skus]
    )
    inventory, parameters = simulate_inventory(
        daily, skus, pd.Timestamp("2011-08-28"), config["inventory_simulation"], 42
    )
    return daily, inventory, parameters


def test_simulation_is_valid_labelled_and_repeatable(simulated, config):
    daily, inventory, parameters = simulated
    check_inventory(inventory)
    assert set(inventory["data_origin"]) == {"synthetic"}
    again, _ = simulate_inventory(
        daily, parameters["sku"].tolist(), pd.Timestamp("2011-08-28"), config["inventory_simulation"], 42
    )
    pd.testing.assert_frame_equal(inventory, again)


def test_simulation_conserves_stock(simulated):
    daily, inventory, _ = simulated
    one = inventory[inventory["sku"] == "20000"].reset_index(drop=True)
    demand = (
        daily[daily["sku"] == "20000"]
        .set_index("date")["units"]
        .resample("W-SUN")
        .sum()
        .reindex(one["week"])
        .to_numpy()
    )
    expected = one["on_hand"].shift(1) + one["received"] - (demand - one["lost_units"])
    np.testing.assert_allclose(one["on_hand"].iloc[1:], expected.iloc[1:])


def test_stockout_label_looks_only_at_the_following_weeks(simulated):
    _, inventory, parameters = simulated
    weeks = inventory["week"].drop_duplicates()
    panel = pd.concat(
        [
            pd.DataFrame(
                {
                    "sku": s,
                    "week": weeks,
                    "units": 50.0,
                    "revenue": 50.0,
                    "orders": 5.0,
                    "largest_order": 10.0,
                    "price": 1.0,
                }
            )
            for s in parameters["sku"]
        ]
    )
    inventory = inventory.assign(lost_units=0.0, on_hand=10.0)
    target = (inventory["sku"] == "20001") & (inventory["week"] == weeks.iloc[30])
    inventory.loc[target, "lost_units"] = 5.0
    data = stockout.build_snapshots(inventory, parameters, origin_features(panel), 2)
    positive = data[data["label"] == 1]
    assert positive["week"].tolist() == [weeks.iloc[28], weeks.iloc[29]]
    assert data[data["week"] > weeks.iloc[-3]]["label"].isna().all()


def test_stockout_split_windows_do_not_overlap():
    weeks = pd.date_range("2011-01-02", periods=40, freq="W-SUN")
    data = pd.DataFrame({"week": weeks, "label": 0.0, "label_end": weeks + pd.Timedelta(weeks=2)})
    split = stockout.split_snapshots(data, weeks[15], weeks[28])
    assert data[split == "train"]["label_end"].max() <= data[split == "validation"]["week"].min()
    assert data[split == "validation"]["label_end"].max() <= data[split == "test"]["week"].min()


def test_threshold_favours_recall_when_beta_is_high():
    label = np.array([0, 0, 0, 1, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.7, 0.9])
    assert stockout.best_threshold(label, score, 2.0) <= stockout.best_threshold(label, score, 0.5)
