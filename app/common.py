"""Shared loading, filters and table helpers for every page."""

import pandas as pd
import streamlit as st

from src.data.store import load_report, load_table
from src.optimisation.policy import explain, recommend
from src.settings import load_config

SYNTHETIC_NOTE = "Stock levels, open orders and lead times are simulated. Demand is real."


@st.cache_data(show_spinner="Loading data")
def table(name: str) -> pd.DataFrame:
    return load_table(name)


@st.cache_data
def report(name: str) -> dict:
    return load_report(name)


def as_of() -> pd.Timestamp:
    return pd.Timestamp(load_config()["calendar"]["last_week"])


def stop_if_not_built() -> None:
    try:
        table("products"), report("model_metrics"), table("stockout_current")
    except FileNotFoundError as error:
        st.error(f"The app needs the pipeline outputs. {error}")
        st.stop()


def sidebar_notes() -> None:
    with st.sidebar:
        st.caption(
            f"The demo pages show one retailer's history up to {as_of():%d %B %Y}. {SYNTHETIC_NOTE} To work with current figures, open **Use your own data**."
        )
        st.caption("Built by Meenakshi Singanamala")


def header(title: str, purpose: str) -> None:
    st.title(title)
    st.markdown(purpose)


def product_filter(key: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Search and category filter in one row. The frame must hold sku, description and category."""
    left, right = st.columns([2, 3])
    search = left.text_input("Search products", key=f"{key}_search", placeholder="Name or product code")
    chosen = right.multiselect(
        "Category", sorted(frame["category"].unique()), key=f"{key}_category", placeholder="All categories"
    )
    if search.strip():
        text = search.strip().lower()
        frame = frame[
            frame["description"].str.lower().str.contains(text, regex=False)
            | frame["sku"].str.lower().str.contains(text, regex=False)
        ]
    if chosen:
        frame = frame[frame["category"].isin(chosen)]
    return frame


def product_picker(label: str, frame: pd.DataFrame, key: str) -> str:
    # Best sellers of the last quarter first, so the page never opens on a discontinued product.
    weekly = table("sales_weekly")
    recent = weekly[weekly["week"] > as_of() - pd.Timedelta(weeks=13)].groupby("sku")["units"].sum()
    names = frame.drop_duplicates("sku").set_index("sku")["description"]
    names = names.loc[recent.reindex(names.index).sort_values(ascending=False, kind="stable").index]
    return st.selectbox(label, names.index, format_func=lambda sku: f"{names[sku].title()} ({sku})", key=key)


def date_filter(
    key: str, first: pd.Timestamp, last: pd.Timestamp, start: pd.Timestamp | None = None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    chosen = st.date_input(
        "Period",
        ((start or first).date(), last.date()),
        min_value=first.date(),
        max_value=last.date(),
        key=f"{key}_dates",
        format="DD/MM/YYYY",
    )
    if len(chosen) != 2:
        st.info("Choose an end date to update the page.")
        st.stop()
    return pd.Timestamp(chosen[0]), pd.Timestamp(chosen[1])


def stop_if_empty(
    frame: pd.DataFrame, message: str = "No products match these filters. Clear the search or choose another category."
) -> None:
    if frame.empty:
        st.info(message)
        st.stop()


def download(label: str, frame: pd.DataFrame, filename: str) -> None:
    st.download_button(
        label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv", icon=":material/download:"
    )


@st.cache_data
def recommendations(service_level: float, cycle_cover_days: int, lead_time_change: int = 0) -> pd.DataFrame:
    """Recalculate the reorder plan for the chosen settings."""
    policy = load_config()["inventory_policy"]
    items = (
        table("products")
        .merge(table("synthetic_parameters").drop(columns="data_origin"), on="sku")
        .merge(table("stockout_current"), on="sku")
        .merge(table("forecast_errors"), on="sku")
        .rename(columns={"planned_lead_days": "lead_days"})
    )
    items["lead_days"] = (items["lead_days"] + lead_time_change).clip(lower=1)
    weekly = (
        table("forecast_next").pivot(index="sku", columns="horizon", values="forecast").loc[items["sku"]].to_numpy()
    )
    plan = recommend(
        items,
        weekly,
        service_level,
        policy["review_days"],
        cycle_cover_days,
        policy["lead_time_sd_days"],
        policy["overstock_days"],
    )
    threshold = report("model_metrics")["stockout"]["threshold"]
    plan["risk"] = "Low"
    plan.loc[plan["stockout_probability"] >= threshold, "risk"] = "Medium"
    plan.loc[plan["stockout_probability"] >= policy["high_risk_probability"], "risk"] = "High"
    plan.loc[plan["on_hand"] == 0, "risk"] = "Out of stock"
    plan["drivers"] = plan["drivers"].fillna("Already out of stock")
    plan["reason"] = [explain(row, service_level, policy["review_days"]) for _, row in plan.iterrows()]
    return plan


def default_plan() -> pd.DataFrame:
    policy = load_config()["inventory_policy"]
    return recommendations(policy["service_level"], policy["cycle_cover_days"])
