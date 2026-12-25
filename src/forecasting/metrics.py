"""Forecast accuracy measures.

MAPE is left out on purpose: about one product-week in eight has zero demand, where it is undefined.
"""

import numpy as np


def forecast_metrics(actual, predicted) -> dict[str, float]:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if len(actual) == 0:
        raise ValueError("Cannot score an empty forecast")
    error = predicted - actual
    total = actual.sum()
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "wape": float(np.abs(error).sum() / total) if total else float("nan"),
        "bias": float(error.sum() / total) if total else float("nan"),
    }
