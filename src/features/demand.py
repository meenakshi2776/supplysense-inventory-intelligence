"""Demand features computed as of an origin week.

Contract: every feature for origin week t uses sales from week t or earlier. The target for
horizon h is the demand in week t+h. `tests/test_features.py` checks this by rewriting the future
and confirming that no feature changes.
"""

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3)
WINDOWS = (4, 8, 13, 26)

STATIC_FEATURES = ["category_code"]
ORIGIN_FEATURES = (
    [f"lag_{lag}" for lag in LAGS]
    + [f"mean_{w}" for w in WINDOWS]
    + [
        "std_13",
        "cv_13",
        "zero_share_13",
        "max_13",
        "trend_4_13",
        "orders_mean_4",
        "largest_order_share_4",
        "price_ratio",
        "weeks_since_sale",
        "total_trend_4_13",
    ]
)
TARGET_WEEK_FEATURES = [
    "horizon",
    "week_sin",
    "week_cos",
    "weeks_to_christmas",
    "is_closure_week",
    "last_year",
    "last_year_smooth",
    "last_year_ratio",
]
FEATURES = STATIC_FEATURES + ORIGIN_FEATURES + TARGET_WEEK_FEATURES


def origin_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Rolling history features, one row per product and origin week."""
    panel = panel.sort_values(["sku", "week"]).reset_index(drop=True)
    out = panel[["sku", "week", "units"]].copy()
    by_sku = panel.groupby("sku", sort=False)

    def rolling(column: str, window: int, how: str, min_periods: int | None = None) -> pd.Series:
        result = by_sku[column].rolling(window, min_periods=min_periods or window)
        return getattr(result, how)().reset_index(level=0, drop=True)

    for lag in LAGS:
        out[f"lag_{lag}"] = by_sku["units"].shift(lag)
    for window in WINDOWS:
        out[f"mean_{window}"] = rolling("units", window, "mean")
    out["std_13"] = rolling("units", 13, "std")
    out["cv_13"] = out["std_13"] / out["mean_13"].where(out["mean_13"] > 0)
    out["max_13"] = rolling("units", 13, "max")
    panel["is_zero"] = (panel["units"] == 0).astype(float)
    out["zero_share_13"] = (
        panel.groupby("sku", sort=False)["is_zero"].rolling(13).mean().reset_index(level=0, drop=True)
    )
    out["trend_4_13"] = out["mean_4"] / out["mean_13"].where(out["mean_13"] > 0)
    out["orders_mean_4"] = rolling("orders", 4, "mean")
    out["largest_order_share_4"] = rolling("largest_order", 4, "max") / (4 * out["mean_4"]).where(out["mean_4"] > 0)
    out["price_ratio"] = panel["price"] / rolling("price", 13, "mean", min_periods=1)

    position = by_sku.cumcount()
    last_sale = position.where(panel["units"] > 0).groupby(panel["sku"]).ffill()
    out["weeks_since_sale"] = position - last_sale

    total = panel.groupby("week")["units"].sum()
    out["total_trend_4_13"] = out["week"].map(total.rolling(4).mean() / total.rolling(13).mean())
    return out


def calendar_features(target_week: pd.Series) -> pd.DataFrame:
    """Facts about the target week that are known in advance."""
    week = pd.to_datetime(target_week)
    day_of_year = week.dt.dayofyear
    christmas = pd.to_datetime(week.dt.year.astype(str) + "-12-25")
    weeks_to = np.ceil((christmas - week).dt.days / 7)
    weeks_to = weeks_to.where(weeks_to >= 0, 52)
    return pd.DataFrame(
        {
            "week_sin": np.sin(2 * np.pi * day_of_year / 365.25),
            "week_cos": np.cos(2 * np.pi * day_of_year / 365.25),
            "weeks_to_christmas": weeks_to.clip(upper=26),
            # The shop shuts between Christmas and New Year in both years of data.
            "is_closure_week": (
                (week.dt.month == 12) & (week.dt.day >= 26) | (week.dt.month == 1) & (week.dt.day <= 4)
            ).astype(int),
        }
    )


def supervised_frame(panel: pd.DataFrame, categories: pd.Series, horizons: list[int]) -> pd.DataFrame:
    """Stack all origins and horizons. Rows beyond the last observed week have a missing target."""
    base = origin_features(panel)
    actual = panel.set_index(["sku", "week"])["units"]
    smooth = (
        panel.sort_values(["sku", "week"])
        .groupby("sku")["units"]
        .rolling(3, center=True)
        .mean()
        .reset_index(level=0, drop=True)
    )
    smooth = pd.Series(
        smooth.to_numpy(), index=pd.MultiIndex.from_frame(panel.sort_values(["sku", "week"])[["sku", "week"]])
    )

    frames = []
    for horizon in horizons:
        frame = base.copy()
        frame["horizon"] = horizon
        frame["target_week"] = frame["week"] + pd.Timedelta(weeks=horizon)
        # 52 weeks before the target. The smoothed value looks one week past it, which is still
        # 51-h weeks before the origin for every horizon used here.
        year_ago = pd.MultiIndex.from_arrays([frame["sku"], frame["target_week"] - pd.Timedelta(weeks=52)])
        frame["last_year"] = actual.reindex(year_ago).to_numpy()
        frame["last_year_smooth"] = smooth.reindex(year_ago).to_numpy()
        origin_year_ago = pd.MultiIndex.from_arrays([frame["sku"], frame["week"] - pd.Timedelta(weeks=52)])
        level_year_ago = base.set_index(["sku", "week"])["mean_4"].reindex(origin_year_ago).to_numpy()
        frame["last_year_ratio"] = frame["last_year_smooth"] / np.where(level_year_ago > 0, level_year_ago, np.nan)
        target_index = pd.MultiIndex.from_arrays([frame["sku"], frame["target_week"]])
        frame["target"] = actual.reindex(target_index).to_numpy()
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data = pd.concat([data, calendar_features(data["target_week"])], axis=1)
    codes = {name: code for code, name in enumerate(sorted(categories.unique()))}
    data["category_code"] = data["sku"].map(categories).map(codes)
    return data


def split_by_target_week(
    data: pd.DataFrame, first_origin: pd.Timestamp, train_end: pd.Timestamp, validation_end: pd.Timestamp
) -> pd.Series:
    """Chronological split.

    Validation and test origins must also fall on or after the previous period's end, so each
    period is forecast only from its own starting point onwards.
    """
    split = pd.Series("excluded", index=data.index)
    known = data["target"].notna()
    split[known & (data["week"] >= first_origin) & (data["target_week"] <= train_end)] = "train"
    split[known & (data["week"] >= train_end) & (data["target_week"] <= validation_end)] = "validation"
    split[known & (data["week"] >= validation_end)] = "test"
    return split
