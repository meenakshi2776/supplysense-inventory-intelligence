"""Flag unusual product-weeks and unusual stock write-offs, with a reason for each flag.

Two detectors run side by side:
* a robust z-score of log demand against the product's own trailing median and MAD
* an Isolation Forest over several ratios, which can catch odd combinations such as normal volume
  that came from a single order

History windows exclude the week being judged.
"""

import numpy as np
import pandas as pd

RATIO_FEATURES = ["log_ratio", "robust_z", "order_ratio", "order_size_ratio", "largest_share", "price_change"]


def weekly_signals(panel: pd.DataFrame, settings: dict) -> pd.DataFrame:
    data = panel.sort_values(["sku", "week"]).reset_index(drop=True)
    data["log_units"] = np.log1p(data["units"])
    data["order_size"] = data["units"] / data["orders"].where(data["orders"] > 0)
    by_sku = data.groupby("sku", sort=False)
    window, minimum = settings["history_weeks"], settings["min_history_weeks"]

    def trailing(column: str, how) -> pd.Series:
        shifted = by_sku[column].shift(1)
        rolling = shifted.groupby(data["sku"], sort=False).rolling(window, min_periods=minimum)
        result = rolling.median() if how == "median" else rolling.apply(how, raw=True)
        return result.reset_index(level=0, drop=True)

    data["typical_log"] = trailing("log_units", "median")
    data["typical_units"] = np.expm1(data["typical_log"])
    mad = trailing("log_units", lambda values: np.median(np.abs(values - np.median(values))))
    # A floor on the spread stops very steady products from being flagged for trivial changes.
    data["robust_z"] = (data["log_units"] - data["typical_log"]) / (1.4826 * mad).clip(lower=0.25)
    data["log_ratio"] = data["log_units"] - data["typical_log"]
    data["typical_orders"] = trailing("orders", "median")
    data["order_ratio"] = np.log1p(data["orders"]) - np.log1p(data["typical_orders"])
    data["typical_order_size"] = trailing("order_size", "median")
    data["order_size_ratio"] = (np.log1p(data["order_size"]) - np.log1p(data["typical_order_size"])).fillna(0)
    data["largest_share"] = (data["largest_order"] / data["units"].where(data["units"] > 0)).fillna(0)
    data["typical_price"] = trailing("price", "median")
    data["price_change"] = (data["price"] / data["typical_price"] - 1).fillna(0).clip(-1, 3)
    return data


def is_closure(week: pd.Series) -> pd.Series:
    """Weeks when the shop was shut or partly shut; low demand then is expected."""
    return ((week.dt.month == 12) & (week.dt.day >= 24)) | ((week.dt.month == 1) & (week.dt.day <= 9))


def explain_flag(row: pd.Series, settings: dict) -> tuple[str, str]:
    """Return (kind, reason) for a flagged product-week."""
    typical, units = row["typical_units"], row["units"]
    context = f"{units:,.0f} units against a typical {typical:,.0f}"
    price = (
        f" Average price was {row['price_change']:+.0%} against its usual level."
        if abs(row["price_change"]) >= 0.15
        else ""
    )
    if row["log_ratio"] < 0 and row["robust_z"] <= -settings["robust_z"]:
        kind = "No sales" if units == 0 else "Demand drop"
        return (
            kind,
            f"{context} over the previous {settings['history_weeks']} weeks. Check availability, listing status or a range change.{price}",
        )
    if row["robust_z"] >= settings["robust_z"]:
        times = f", {units / typical:,.1f} times normal" if typical >= 5 else ""
        if row["largest_share"] >= settings["bulk_order_share"]:
            return "Bulk order", (
                f"{context}{times}. One order made up {row['largest_share']:.0%} of the week, "
                f"so this is more likely a wholesale purchase than wider demand.{price}"
            )
        return (
            "Demand surge",
            f"{context}{times}, spread over {row['orders']:,.0f} orders (typically {row['typical_orders']:,.0f}).{price}",
        )
    if abs(row["price_change"]) >= 0.3:
        return "Price shift", f"Average price moved {row['price_change']:+.0%} against its usual level; {context}."
    return "Unusual order mix", (
        f"{context}, from {row['orders']:,.0f} orders averaging {row['order_size'] if row['orders'] else 0:,.0f} units "
        f"(typically {row['typical_order_size']:,.0f}). The combination is rare even though volume alone is not extreme.{price}"
    )


def detect(panel: pd.DataFrame, settings: dict, fit_until: pd.Timestamp, seed: int) -> pd.DataFrame:
    """Score every product-week. The Isolation Forest is fitted on weeks up to `fit_until` only."""
    from sklearn.ensemble import IsolationForest

    data = weekly_signals(panel, settings)
    usable = data["robust_z"].notna() & ~is_closure(data["week"])
    ratios = data[RATIO_FEATURES].fillna(0)
    forest = IsolationForest(
        n_estimators=200, contamination=settings["isolation_forest_contamination"], random_state=seed, n_jobs=-1
    )
    forest.fit(ratios[usable & (data["week"] <= fit_until)])
    material = (data["units"] - data["typical_units"]).abs() >= settings["min_unit_change"]
    data["statistical_flag"] = usable & material & (data["robust_z"].abs() >= settings["robust_z"])
    data["forest_flag"] = usable & material & (forest.predict(ratios) == -1)
    data["forest_score"] = -forest.score_samples(ratios)
    data["flagged"] = data["statistical_flag"] | data["forest_flag"]
    return data


def flagged_events(scored: pd.DataFrame, settings: dict) -> pd.DataFrame:
    events = scored[scored["flagged"]].copy()
    reasons = [explain_flag(row, settings) for _, row in events.iterrows()]
    events["kind"], events["reason"] = [r[0] for r in reasons], [r[1] for r in reasons]
    events["detected_by"] = np.select(
        [events["statistical_flag"] & events["forest_flag"], events["statistical_flag"]],
        ["Both", "Robust z-score"],
        "Isolation Forest",
    )
    return events


def injection_test(
    panel: pd.DataFrame, settings: dict, fit_until: pd.Timestamp, seed: int, share: float = 0.02
) -> pd.DataFrame:
    """There are no labelled anomalies, so plant known ones after `fit_until` and count how many are found.

    A planted week is set to a multiple of that product's typical week, for products that usually sell
    at least 20 units. The order count scales with it, so these mimic broad surges, not bulk orders.
    """
    rng = np.random.default_rng(seed)
    panel = panel.sort_values(["sku", "week"]).reset_index(drop=True)
    typical = weekly_signals(panel, settings)["typical_units"]
    usable = (panel["week"] > fit_until) & (typical >= 20) & (panel["units"] > 0) & ~is_closure(panel["week"])
    candidates = panel.index[usable]
    rows = []
    for name, factor in (("3x surge", 3.0), ("5x surge", 5.0), ("10x surge", 10.0), ("Demand stops", 0.0)):
        planted = rng.choice(candidates, size=int(len(candidates) * share), replace=False)
        altered = panel.copy()
        scale = factor * typical[planted] / panel.loc[planted, "units"]
        for column in ("units", "revenue", "orders"):
            altered[column] = altered[column].astype(float)
            altered.loc[planted, column] *= scale
        altered.loc[planted, "largest_order"] = np.minimum(
            altered.loc[planted, "largest_order"], altered.loc[planted, "units"]
        )
        scored = detect(altered, settings, fit_until, seed).set_index(["sku", "week"])
        hit = scored.loc[
            pd.MultiIndex.from_frame(altered.loc[planted, ["sku", "week"]]),
            ["statistical_flag", "forest_flag", "flagged"],
        ]
        rows.append(
            {
                "injected": name,
                "planted": len(planted),
                "found_z_score": float(hit["statistical_flag"].mean()),
                "found_isolation_forest": float(hit["forest_flag"].mean()),
                "found_either": float(hit["flagged"].mean()),
            }
        )
    return pd.DataFrame(rows)


def flag_adjustments(adjustments: pd.DataFrame, weekly_units: pd.Series) -> pd.DataFrame:
    """Rank real stock write-offs by size relative to the product's normal weekly sales."""
    data = adjustments[adjustments["quantity"] < 0].copy()
    data["units_removed"] = -data["quantity"]
    data["weeks_of_sales"] = data["units_removed"] / data["sku"].map(weekly_units)
    log = np.log1p(data["units_removed"])
    median = log.median()
    spread = max(1.4826 * (log - median).abs().median(), 0.25)
    data["robust_z"] = (log - median) / spread
    data["unusual"] = (data["weeks_of_sales"] >= 1) | (data["robust_z"] >= 3)
    return data.sort_values("units_removed", ascending=False)
