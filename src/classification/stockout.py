"""Predict whether a product that is in stock today will run out within the next two weeks.

Label: 1 if any customer demand goes unserved during the `label_weeks` weeks after the snapshot.
Demand is real; the stock level it is compared with is simulated, so scores describe how well the
method works on this simulation, not on a live warehouse.
"""

import numpy as np
import pandas as pd

from src.features.demand import calendar_features

FEATURES = [
    "on_hand",
    "on_order",
    "days_to_next_receipt",
    "planned_lead_days",
    "days_cover_4",
    "days_cover_13",
    "position_cover_4",
    "gap_to_receipt",
    "mean_4",
    "mean_13",
    "std_13",
    "cv_13",
    "max_13_over_on_hand",
    "zero_share_13",
    "trend_4_13",
    "orders_mean_4",
    "largest_order_share_4",
    "last_year_growth",
    "week_sin",
    "week_cos",
    "weeks_to_christmas",
]
MAX_COVER = 365.0


def build_snapshots(
    inventory: pd.DataFrame, parameters: pd.DataFrame, origin: pd.DataFrame, label_weeks: int
) -> pd.DataFrame:
    """One row per product and week-end, using only what is known at that moment, plus the label."""
    data = inventory.merge(parameters[["sku", "planned_lead_days"]], on="sku").merge(origin, on=["sku", "week"])
    data = data.sort_values(["sku", "week"]).reset_index(drop=True)
    lost = data.groupby("sku")["lost_units"]
    future = pd.concat([lost.shift(-step) for step in range(1, label_weeks + 1)], axis=1)
    data["label"] = (future > 0).any(axis=1).astype(float).where(future.notna().all(axis=1))
    data["label_end"] = data["week"] + pd.Timedelta(weeks=label_weeks)

    def cover(stock: pd.Series, weekly_rate: pd.Series) -> pd.Series:
        return (stock / (weekly_rate / 7).where(weekly_rate > 0)).fillna(MAX_COVER).clip(upper=MAX_COVER)

    data["days_cover_4"] = cover(data["on_hand"], data["mean_4"])
    data["days_cover_13"] = cover(data["on_hand"], data["mean_13"])
    data["position_cover_4"] = cover(data["on_hand"] + data["on_order"], data["mean_4"])
    data["gap_to_receipt"] = data["days_cover_4"] - data["days_to_next_receipt"].clip(upper=30)
    data["max_13_over_on_hand"] = data["max_13"] / data["on_hand"].clip(lower=1)
    # Growth from this point to the following fortnight in the previous year.
    units = data.set_index(["sku", "week"])["units"]
    ahead = (
        sum(
            units.reindex(
                pd.MultiIndex.from_arrays([data["sku"], data["week"] - pd.Timedelta(weeks=52 - step)])
            ).to_numpy()
            for step in (1, 2)
        )
        / 2
    )
    year_ago = (
        data.set_index(["sku", "week"])["mean_4"]
        .reindex(pd.MultiIndex.from_arrays([data["sku"], data["week"] - pd.Timedelta(weeks=52)]))
        .to_numpy()
    )
    data["last_year_growth"] = np.clip(ahead / np.where(year_ago > 0, year_ago, np.nan), 0, 10)
    data = pd.concat([data, calendar_features(data["week"] + pd.Timedelta(weeks=1))], axis=1)
    # A product already at zero is an open problem, not a prediction.
    return data[data["on_hand"] > 0].reset_index(drop=True)


def split_snapshots(data: pd.DataFrame, train_end: pd.Timestamp, validation_end: pd.Timestamp) -> pd.Series:
    """Chronological split with label windows fully inside each period, so no window straddles two."""
    split = pd.Series("excluded", index=data.index)
    known = data["label"].notna()
    split[known & (data["label_end"] <= train_end)] = "train"
    split[known & (data["week"] >= train_end) & (data["label_end"] <= validation_end)] = "validation"
    split[known & (data["week"] >= validation_end)] = "test"
    return split


class CoverRule:
    """Baseline a planner could run in a spreadsheet: less cover means more risk."""

    def fit(self, features: pd.DataFrame, label: pd.Series) -> "CoverRule":
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        score = 1 / (1 + features["days_cover_4"].to_numpy(float) / 14)
        return np.column_stack([1 - score, score])


def build_candidates(seed: int, positive_weight: float) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    xgb = dict(
        n_estimators=300,
        learning_rate=0.04,
        max_depth=4,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        eval_metric="logloss",
    )
    return {
        "Days-of-cover rule": CoverRule(),
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, max_features=0.4, random_state=seed, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(**xgb),
        "XGBoost (class-weighted)": XGBClassifier(**xgb, scale_pos_weight=positive_weight),
    }


def best_threshold(label: np.ndarray, score: np.ndarray, beta: float) -> float:
    """Threshold with the highest F-beta on the data given (validation data in training)."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(label, score)
    precision, recall = precision[:-1], recall[:-1]
    denominator = beta**2 * precision + recall
    f = np.divide(
        (1 + beta**2) * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    return float(thresholds[f.argmax()])


def score_classifier(label: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    flagged = score >= threshold
    tn, fp, fn, tp = confusion_matrix(label, flagged, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(label, score)),
        "roc_auc": float(roc_auc_score(label, score)),
        "precision": float(precision_score(label, flagged, zero_division=0)),
        "recall": float(recall_score(label, flagged)),
        "f1": float(f1_score(label, flagged)),
        "brier": float(brier_score_loss(label, score)),
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "positive_rate": float(np.mean(label)),
    }


def evaluate_candidates(data: pd.DataFrame, beta: float, seed: int):
    """Choose by validation PR-AUC. Returns scores, winner, threshold, test predictions and the fitted winner."""
    parts = {name: data[data["split"] == name] for name in ("train", "validation", "test")}
    y = {name: part["label"].to_numpy(int) for name, part in parts.items()}
    weight = (y["train"] == 0).sum() / max((y["train"] == 1).sum(), 1)
    rows, fitted, thresholds = [], {}, {}
    for name, model in build_candidates(seed, weight).items():
        fitted[name] = model.fit(parts["train"][FEATURES], y["train"])
        validation_score = model.predict_proba(parts["validation"][FEATURES])[:, 1]
        thresholds[name] = best_threshold(y["validation"], validation_score, beta)
        for split, score in (
            ("validation", validation_score),
            ("test", model.predict_proba(parts["test"][FEATURES])[:, 1]),
        ):
            rows.append({"model": name, "split": split, **score_classifier(y[split], score, thresholds[name])})
    scores = pd.DataFrame(rows)
    winner = scores[scores["split"] == "validation"].sort_values("pr_auc", ascending=False).iloc[0]["model"]
    test = parts["test"][["sku", "week", "label"]].assign(
        probability=fitted[winner].predict_proba(parts["test"][FEATURES])[:, 1]
    )
    return scores, winner, thresholds[winner], test, fitted[winner]
