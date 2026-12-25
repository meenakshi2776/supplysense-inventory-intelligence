"""Step 2: compare models chronologically, record honest scores and save the final models."""

import _path  # noqa: F401
import pandas as pd

from src.analytics.importance import permutation_importance
from src.classification import stockout
from src.data.store import load_table, save_report, save_table, save_xgboost
from src.features.demand import FEATURES, origin_features, split_by_target_week, supervised_frame
from src.forecasting.intervals import apply_interval, fit_interval
from src.forecasting.metrics import forecast_metrics
from src.forecasting.models import GlobalModel, build_candidates
from src.forecasting.train import evaluate_candidates, fit_final
from src.optimisation.backtest import compare_policies
from src.settings import load_config


def period(data: pd.DataFrame, split: str, column: str) -> list:
    dates = data.loc[data["split"] == split, column]
    return [dates.min().date(), dates.max().date()]


def main() -> None:
    config = load_config()
    seed, settings = config["seed"], config["forecasting"]
    calendar = {key: pd.Timestamp(value) for key, value in config["calendar"].items()}
    panel, products, daily = load_table("sales_weekly"), load_table("products"), load_table("sales_daily")

    # --- demand forecasting ---
    data = supervised_frame(panel, products.set_index("sku")["category"], settings["horizons"])
    first_origin = calendar["first_week"] + pd.Timedelta(weeks=settings["first_origin_week"])
    data["split"] = split_by_target_week(data, first_origin, calendar["train_end"], calendar["validation_end"])
    scores, winner, predictions = evaluate_candidates(data, settings, seed)
    chosen = predictions[predictions["model"] == winner]
    validation, test = chosen[chosen["split"] == "validation"], chosen[chosen["split"] == "test"]

    quantiles = config["forecast_interval"]
    interval = fit_interval(
        validation["target"], validation["predicted"], quantiles["lower"], quantiles["upper"], settings["tweedie_power"]
    )
    low, high = apply_interval(test["predicted"], interval)
    coverage = float(((test["target"] >= low) & (test["target"] <= high)).mean())

    trained = build_candidates(settings, seed)[winner].fit(data[data["split"] == "train"])
    importance = permutation_importance(
        data[data["split"] == "validation"],
        FEATURES,
        lambda d: forecast_metrics(d["target"], trained.predict(d))["wape"],
        seed,
    )
    final = fit_final(data, winner, settings, seed)
    if not isinstance(final, GlobalModel) or not hasattr(final.estimator, "get_booster"):
        raise TypeError(
            f"The selected model is {winner}; score.py only loads XGBoost models. Extend src/data/store.py before publishing."
        )
    save_xgboost("demand_forecast", final.estimator)

    by_category = test.merge(products[["sku", "category"]], on="sku")
    category_scores = [
        {"category": name, "products": part["sku"].nunique(), **forecast_metrics(part["target"], part["predicted"])}
        for name, part in by_category.groupby("category")
    ]
    # Errors from both held-out periods feed safety stock for the live recommendation.
    errors = ((chosen["predicted"] - chosen["target"]) ** 2).groupby(chosen["sku"]).mean().pow(0.5)
    save_table("forecast_errors", errors.rename("weekly_error_rmse").reset_index())
    save_table("forecast_backtest", predictions[predictions["model"].isin([winner, "Moving average (4 weeks)"])])

    # --- stockout risk ---
    inventory, parameters = load_table("synthetic_inventory_weekly"), load_table("synthetic_parameters")
    rules = config["stockout_model"]
    snapshots = stockout.build_snapshots(inventory, parameters, origin_features(panel), rules["label_weeks"])
    snapshots["split"] = stockout.split_snapshots(snapshots, calendar["train_end"], calendar["validation_end"])
    risk_scores, risk_winner, threshold, risk_test, risk_fitted = stockout.evaluate_candidates(
        snapshots, rules["fbeta"], seed
    )
    from sklearn.metrics import average_precision_score

    held = snapshots[snapshots["split"] == "validation"]
    risk_importance = permutation_importance(
        held,
        stockout.FEATURES,
        lambda d: -average_precision_score(d["label"], risk_fitted.predict_proba(d[stockout.FEATURES])[:, 1]),
        seed,
    )
    labelled = snapshots[snapshots["label"].notna()]
    positive_weight = (labelled["label"] == 0).sum() / labelled["label"].sum()
    risk_final = stockout.build_candidates(seed, positive_weight)[risk_winner].fit(
        labelled[stockout.FEATURES], labelled["label"].astype(int)
    )
    save_xgboost("stockout_risk", risk_final)
    save_table("stockout_test_predictions", risk_test)

    # --- does a better forecast make a better reorder decision? ---
    methods = [
        "Naive (last week)",
        "Moving average (4 weeks)",
        "Moving average (13 weeks)",
        "XGBoost (log, absolute error)",
        winner,
    ]
    policies = compare_policies(
        daily,
        predictions,
        inventory,
        parameters,
        calendar["validation_end"],
        calendar["last_week"],
        list(dict.fromkeys(methods)),
        config["inventory_policy"],
        config["inventory_simulation"],
        seed,
    )

    save_report(
        "model_metrics",
        {
            "forecasting": {
                "selected": winner,
                "max_abs_bias": settings["max_abs_bias"],
                "scores": scores.to_dict("records"),
                "target_weeks": {s: period(data, s, "target_week") for s in ("train", "validation", "test")},
                "rows": data["split"].value_counts().to_dict(),
                "interval": interval,
                "interval_nominal": quantiles["upper"] - quantiles["lower"],
                "interval_test_coverage": coverage,
                "importance": importance.to_dict("records"),
                "category_scores": category_scores,
            },
            "stockout": {
                "selected": risk_winner,
                "threshold": threshold,
                "fbeta": rules["fbeta"],
                "label_weeks": rules["label_weeks"],
                "scores": risk_scores.to_dict("records"),
                "snapshot_weeks": {s: period(snapshots, s, "week") for s in ("train", "validation", "test")},
                "rows": snapshots["split"].value_counts().to_dict(),
                "importance": risk_importance.to_dict("records"),
            },
            "policy_backtest": policies.to_dict("records"),
        },
    )
    best = next(
        r for r in scores.to_dict("records") if r["model"] == winner and r["split"] == "test" and r["horizon"] == "all"
    )
    print(
        f"Forecast model: {winner}, test WAPE {best['wape']:.3f}. Stockout model: {risk_winner}, threshold {threshold:.3f}"
    )


if __name__ == "__main__":
    main()
