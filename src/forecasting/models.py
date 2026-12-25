"""Baselines and machine-learning candidates behind one fit/predict interface."""

import numpy as np
import pandas as pd

from src.features.demand import FEATURES


class Baseline:
    """A rule that needs no training; missing values fall back to the four-week average."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, data: pd.DataFrame) -> "Baseline":
        return self

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        return data[self.column].fillna(data["mean_4"]).to_numpy(float)


class GlobalModel:
    """One model for all products and horizons.

    With `log_target` the model learns log1p(units), which targets the typical week and limits the
    pull of rare wholesale orders. The price is a downward bias in totals, so bias is reported.
    """

    def __init__(self, estimator, log_target: bool):
        self.estimator = estimator
        self.log_target = log_target

    def fit(self, data: pd.DataFrame) -> "GlobalModel":
        target = data["target"].to_numpy(float)
        self.estimator.fit(data[FEATURES], np.log1p(target) if self.log_target else target)
        return self

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict(data[FEATURES])
        return np.clip(np.expm1(raw) if self.log_target else raw, 0, None)


def build_candidates(config: dict, seed: int) -> dict:
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor

    xgb = {**config["xgboost"], "random_state": seed, "n_jobs": -1, "tree_method": "hist"}
    return {
        "Naive (last week)": Baseline("lag_0"),
        "Seasonal naive (same week last year)": Baseline("last_year"),
        "Moving average (4 weeks)": Baseline("mean_4"),
        "Moving average (13 weeks)": Baseline("mean_13"),
        "Random Forest (log)": GlobalModel(
            RandomForestRegressor(**config["random_forest"], random_state=seed, n_jobs=-1), log_target=True
        ),
        "Random Forest": GlobalModel(
            RandomForestRegressor(**config["random_forest"], random_state=seed, n_jobs=-1), log_target=False
        ),
        "XGBoost (log)": GlobalModel(XGBRegressor(**xgb, objective="reg:squarederror"), log_target=True),
        "XGBoost (log, absolute error)": GlobalModel(
            XGBRegressor(**xgb, objective="reg:absoluteerror"), log_target=True
        ),
        "XGBoost (Tweedie)": GlobalModel(
            XGBRegressor(**xgb, objective="reg:tweedie", tweedie_variance_power=config["tweedie_power"]),
            log_target=False,
        ),
    }
