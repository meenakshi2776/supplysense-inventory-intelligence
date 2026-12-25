"""Prediction ranges from past errors.

Errors grow with volume, so each one is scaled by forecast**power before taking quantiles. The power
is half the Tweedie variance power, which is the model's own assumption about how spread grows.
"""

import numpy as np


def fit_interval(actual, predicted, lower: float, upper: float, tweedie_power: float) -> dict[str, float]:
    predicted = np.asarray(predicted, float)
    scaled = (np.asarray(actual, float) - predicted) / (predicted + 1) ** (tweedie_power / 2)
    return {
        "low": float(np.quantile(scaled, lower)),
        "high": float(np.quantile(scaled, upper)),
        "power": tweedie_power / 2,
    }


def apply_interval(predicted, interval: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.asarray(predicted, float)
    scale = (predicted + 1) ** interval["power"]
    return np.clip(predicted + interval["low"] * scale, 0, None), predicted + interval["high"] * scale
