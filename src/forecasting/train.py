"""Compare forecasting models on validation, then score the chosen one on the untouched test period."""

import pandas as pd

from src.forecasting.metrics import forecast_metrics
from src.forecasting.models import build_candidates


def select_model(scores: pd.DataFrame, max_abs_bias: float) -> str:
    """Lowest validation WAPE among models whose total bias is within the limit.

    WAPE alone rewards predicting the typical (median) week. Demand here is skewed by wholesale
    orders, so such a model under-forecasts total volume and a reorder engine built on it would
    run short. Stock planning needs a forecast of the average, hence the bias limit.
    """
    overall = scores[(scores["split"] == "validation") & (scores["horizon"] == "all")]
    eligible = overall[overall["bias"].abs() <= max_abs_bias]
    if eligible.empty:
        eligible = overall.loc[[overall["bias"].abs().idxmin()]]
    return eligible.sort_values("wape").iloc[0]["model"]


def evaluate_candidates(data: pd.DataFrame, config: dict, seed: int) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    """Fit on train and score on validation; refit on train+validation and score on test.

    See `select_model` for the choice, which uses validation scores only. Test scores are produced for every model so the
    comparison can be read in full, but they play no part in the choice.
    """
    train, validation, test = (data[data["split"] == name] for name in ("train", "validation", "test"))
    # Validation targets may be used to refit before the test period, because every test origin
    # is on or after the last validation target week.
    refit = data[(data["target_week"] <= validation["target_week"].max()) & data["split"].isin(["train", "validation"])]
    rows, predictions = [], []
    for name, model in build_candidates(config, seed).items():
        for split, fit_on, score_on in (("validation", train, validation), ("test", refit, test)):
            predicted = model.fit(fit_on).predict(score_on)
            rows.append(
                {"model": name, "split": split, "horizon": "all", **forecast_metrics(score_on["target"], predicted)}
            )
            for horizon, part in score_on.assign(predicted=predicted).groupby("horizon"):
                rows.append(
                    {
                        "model": name,
                        "split": split,
                        "horizon": str(horizon),
                        **forecast_metrics(part["target"], part["predicted"]),
                    }
                )
            predictions.append(
                score_on[["sku", "week", "target_week", "horizon", "target", "split"]].assign(
                    model=name, predicted=predicted
                )
            )
    scores = pd.DataFrame(rows)
    winner = select_model(scores, config["max_abs_bias"])
    return scores, winner, pd.concat(predictions, ignore_index=True)


def fit_final(data: pd.DataFrame, name: str, config: dict, seed: int):
    """Refit the chosen model on every labelled origin, for forecasting beyond the data."""
    return build_candidates(config, seed)[name].fit(data[data["split"] != "excluded"])
