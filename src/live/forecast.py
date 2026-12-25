"""Forecast any business's weekly sales, choosing the method by testing on that business's own history.

The XGBoost model in this project learned from one UK gift shop. Its patterns would not transfer to,
say, a pharmacy, so it is not used here. Simple methods are compared on the user's data instead.
"""

import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd

HORIZONS = 4
MAX_ORIGINS = 12
MIN_HISTORY = 4


def _average(history: np.ndarray, weeks: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # products not yet launched give an empty mean
        level = np.nanmean(history[:, -weeks:], axis=1)
    return np.nan_to_num(level)


def _smoothed(history: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    level = np.full(history.shape[0], np.nan)
    for week in history.T:
        level = np.where(np.isnan(level), week, level + alpha * (np.nan_to_num(week) - level))
    return np.nan_to_num(level)


def _flat(level: np.ndarray) -> np.ndarray:
    return np.repeat(level[:, None], HORIZONS, axis=1)


def _last_year(history: np.ndarray) -> np.ndarray:
    """Recent level, shaped by how sales moved over the same weeks a year earlier."""
    now = _average(history, 8)
    end = history.shape[1] - 52
    before = _average(history[:, :end], 8)
    # Three-week averages: single weeks from one earlier year are too noisy to copy.
    ahead = np.column_stack([_average(history[:, end + step - 1 : end + step + 2], 3) for step in range(HORIZONS)])
    ratio = np.divide(ahead, before[:, None], out=np.ones_like(ahead), where=before[:, None] > 0)
    return now[:, None] * ratio.clip(0.25, 4)


METHODS = {
    "Last week repeated": (1, lambda h: _flat(_average(h, 1))),
    "4-week average": (4, lambda h: _flat(_average(h, 4))),
    "13-week average": (13, lambda h: _flat(_average(h, 13))),
    "Weighted recent weeks": (4, lambda h: _flat(_smoothed(h))),
    "Same weeks last year": (60, _last_year),
}


def backtest(matrix: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Forecast from up to 12 past weeks with each method, using only sales known at that point."""
    values = matrix.to_numpy(float)
    weeks = values.shape[1]
    origins = range(max(MIN_HISTORY, weeks - MAX_ORIGINS), weeks)
    rows, squared = [], {}
    for name, (needed, method) in METHODS.items():
        if origins.start < needed:
            continue
        errors, actuals = [], []
        for origin in origins:
            steps = min(HORIZONS, weeks - origin)
            actual = values[:, origin : origin + steps].copy()
            actual[np.isnan(values[:, origin - 1])] = np.nan  # product was not on sale yet
            errors.append(method(values[:, :origin])[:, :steps] - actual)
            actuals.append(actual)
        error, actual = np.hstack(errors), np.hstack(actuals)
        total = np.nansum(actual)
        rows.append(
            {
                "method": name,
                "wape": np.nansum(np.abs(error)) / total if total else np.nan,
                "bias": np.nansum(error) / total if total else np.nan,
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            squared[name] = np.sqrt(np.nanmean(error**2, axis=1))
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True), squared


def forecast(matrix: pd.DataFrame, max_abs_bias: float) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, str]:
    """Return the next four weeks, each product's typical error, the method scores and the method used."""
    scores, errors = backtest(matrix)
    eligible = scores[scores["bias"].abs() <= max_abs_bias]
    chosen = (eligible if len(eligible) else scores.loc[[scores["bias"].abs().fillna(np.inf).idxmin()]]).iloc[0][
        "method"
    ]
    values = matrix.to_numpy(float)
    ahead = METHODS[chosen][1](values)
    last = matrix.columns[-1]
    table = pd.DataFrame(
        ahead,
        index=matrix.index,
        columns=pd.DatetimeIndex([last + pd.Timedelta(weeks=h) for h in range(1, HORIZONS + 1)]),
    )
    # New products have no tested forecasts. Assume an error as large as the forecast itself.
    error = pd.Series(errors[chosen], index=matrix.index).fillna(table.mean(axis=1))
    return table, error, scores, chosen


def shortage_chance(plan: pd.DataFrame, lead_sd_days: float) -> np.ndarray:
    """Chance that demand before the next order could arrive exceeds stock on hand and on order."""
    days = plan["lead_days"].to_numpy(float)
    daily = plan["daily_forecast"].to_numpy(float)
    spread = np.sqrt(days * plan["weekly_error_rmse"].to_numpy(float) ** 2 / 7 + (daily * lead_sd_days) ** 2)
    gap = plan["position"].to_numpy(float) - daily * days
    score = np.divide(gap, spread, out=np.where(gap >= 0, 10.0, -10.0), where=spread > 0)
    return np.array([1 - NormalDist().cdf(value) for value in score])


def recent_changes(matrix: pd.DataFrame, threshold: float, min_unit_change: float) -> pd.DataFrame:
    """Products whose latest week is far from the median of the 13 weeks before it."""
    values = matrix.to_numpy(float)
    before, latest = values[:, :-1][:, -13:], values[:, -1]
    enough = (~np.isnan(before)).sum(axis=1) >= 7
    before, latest, names = before[enough], latest[enough], matrix.index[enough]
    if not len(names):
        return pd.DataFrame(columns=["key", "latest", "typical", "change"])
    log = np.log1p(before)
    middle = np.nanmedian(log, axis=1)
    spread = np.maximum(1.4826 * np.nanmedian(np.abs(log - middle[:, None]), axis=1), 0.25)
    score, typical = (np.log1p(latest) - middle) / spread, np.expm1(middle)
    flagged = (np.abs(score) >= threshold) & (np.abs(latest - typical) >= min_unit_change)
    result = pd.DataFrame(
        {
            "key": names,
            "latest": latest,
            "typical": typical,
            "change": np.where(score > 0, "Much higher than usual", "Much lower than usual"),
        }
    )
    return result[flagged].reset_index(drop=True)
