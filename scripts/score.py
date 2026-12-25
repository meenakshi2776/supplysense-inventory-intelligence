"""Step 3: load saved models and produce the tables the app shows, as of the last full week."""

import _path  # noqa: F401
import numpy as np
import pandas as pd
import xgboost

from src.anomaly_detection.detect import detect, flag_adjustments, flagged_events, injection_test
from src.classification import stockout
from src.data.store import load_report, load_table, load_xgboost, save_report, save_table
from src.features.demand import FEATURES, origin_features, supervised_frame
from src.forecasting.intervals import apply_interval
from src.settings import load_config

DRIVER_NAMES = {
    "on_hand": "stock on hand",
    "on_order": "units on order",
    "days_to_next_receipt": "days to next receipt",
    "planned_lead_days": "lead time",
    "days_cover_4": "days of cover (4-week rate)",
    "days_cover_13": "days of cover (13-week rate)",
    "position_cover_4": "cover including orders",
    "gap_to_receipt": "cover beyond next receipt",
    "mean_4": "4-week demand",
    "mean_13": "13-week demand",
    "std_13": "demand spread",
    "cv_13": "demand variability",
    "max_13_over_on_hand": "peak week against stock",
    "zero_share_13": "share of quiet weeks",
    "trend_4_13": "recent demand trend",
    "orders_mean_4": "order count",
    "largest_order_share_4": "reliance on large orders",
    "last_year_growth": "same period last year",
    "week_sin": "time of year",
    "week_cos": "time of year",
    "weeks_to_christmas": "weeks to Christmas",
}


def main_drivers(booster: xgboost.Booster, features: pd.DataFrame, count: int = 3) -> list[str]:
    """Largest contributions that push each product's risk up (tree SHAP values from XGBoost)."""
    contributions = booster.predict(xgboost.DMatrix(features), pred_contribs=True)[:, :-1]
    names = [DRIVER_NAMES[column] for column in features.columns]
    result = []
    for row in contributions:
        raising = [names[i] for i in np.argsort(-row) if row[i] > 0.05]
        result.append(", ".join(list(dict.fromkeys(raising))[:count]) or "nothing stands out")
    return result


def main() -> None:
    config, metrics = load_config(), load_report("model_metrics")
    as_of = pd.Timestamp(config["calendar"]["last_week"])
    panel, products = load_table("sales_weekly"), load_table("products")

    data = supervised_frame(panel, products.set_index("sku")["category"], config["forecasting"]["horizons"])
    current = data[data["week"] == as_of]
    predicted = np.clip(load_xgboost("demand_forecast").predict(xgboost.DMatrix(current[FEATURES])), 0, None)
    low, high = apply_interval(predicted, metrics["forecasting"]["interval"])
    save_table(
        "forecast_next", current[["sku", "horizon", "target_week"]].assign(forecast=predicted, low=low, high=high)
    )

    inventory, parameters = load_table("synthetic_inventory_weekly"), load_table("synthetic_parameters")
    snapshots = stockout.build_snapshots(
        inventory, parameters, origin_features(panel), config["stockout_model"]["label_weeks"]
    )
    now = snapshots[snapshots["week"] == as_of]
    booster = load_xgboost("stockout_risk")
    risk = now[["sku"]].assign(
        stockout_probability=booster.predict(xgboost.DMatrix(now[stockout.FEATURES])),
        drivers=main_drivers(booster, now[stockout.FEATURES]),
    )
    stock = inventory[inventory["week"] == as_of][["sku", "on_hand", "on_order", "days_to_next_receipt"]]
    save_table("stockout_current", stock.merge(risk, on="sku", how="left"))

    settings, train_end = config["anomaly"], pd.Timestamp(config["calendar"]["train_end"])
    scored = detect(panel, settings, train_end, config["seed"])
    events = flagged_events(scored, settings)
    save_table(
        "anomalies",
        events[
            [
                "sku",
                "week",
                "units",
                "typical_units",
                "orders",
                "largest_share",
                "price_change",
                "robust_z",
                "forest_score",
                "kind",
                "reason",
                "detected_by",
            ]
        ],
    )
    write_offs = flag_adjustments(load_table("stock_adjustments"), panel.groupby("sku")["units"].mean())
    save_table("write_offs", write_offs)
    judged = scored["robust_z"].notna()
    save_report(
        "anomaly_metrics",
        {
            "weeks_judged": int(judged.sum()),
            "flag_rate": float(scored.loc[judged, "flagged"].mean()),
            "by_kind": events["kind"].value_counts().to_dict(),
            "by_detector": events["detected_by"].value_counts().to_dict(),
            "injection_test": injection_test(panel, settings, train_end, config["seed"]).to_dict("records"),
            "write_offs": int(len(write_offs)),
            "unusual_write_offs": int(write_offs["unusual"].sum()),
        },
    )
    print(f"Scored {len(current['sku'].unique())} products as of {as_of.date()}; {len(events)} unusual product-weeks")


if __name__ == "__main__":
    main()
