"""Permutation importance: how much a score worsens when one feature is shuffled."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def permutation_importance(
    data: pd.DataFrame, features: list[str], loss: Callable[[pd.DataFrame], float], seed: int, repeats: int = 3
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    baseline = loss(data)
    rows = []
    for feature in features:
        shuffled = data.copy()
        change = []
        for _ in range(repeats):
            shuffled[feature] = rng.permutation(data[feature].to_numpy())
            change.append(loss(shuffled) - baseline)
        rows.append({"feature": feature, "importance": float(np.mean(change))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
