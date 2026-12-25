import pandas as pd
import streamlit as st

from app import charts
from app.common import SYNTHETIC_NOTE, date_filter, default_plan, download, header, report, table


def render() -> None:
    header("Executive overview", "Where demand is heading, which products need a decision, and what to look at first.")
    weekly = table("sales_weekly").merge(table("products"), on="sku")
    plan = default_plan()
    last = weekly["week"].max()
    recent = weekly[weekly["week"] > last - pd.Timedelta(weeks=4)]["units"].sum()
    year_ago = weekly[
        (weekly["week"] > last - pd.Timedelta(weeks=56)) & (weekly["week"] <= last - pd.Timedelta(weeks=52))
    ]["units"].sum()
    urgent = plan["risk"].isin(["High", "Out of stock"])

    columns = st.columns(4)
    columns[0].metric("Units sold, last 4 weeks", f"{recent:,.0f}", f"{recent / year_ago - 1:+.0%} on a year earlier")
    columns[1].metric(
        "Out of stock or high risk",
        f"{urgent.sum()} of {len(plan)}",
        help="High risk means a 50% or greater chance of running out within two weeks.",
    )
    columns[2].metric(
        "Products to reorder now",
        f"{plan['order_now'].sum()}",
        help="Stock plus open orders is at or below the reorder point.",
    )
    columns[3].metric(
        "Overstocked products",
        f"{plan['overstocked'].sum()}",
        help="Stock and open orders exceed 120 days of forecast demand.",
    )
    st.caption(
        f"{len(plan)} regularly traded products are tracked. The set was fixed in May 2011 and newer products are not added, which explains part of the fall on last year. {SYNTHETIC_NOTE}"
    )

    st.subheader("Needs attention first")
    attention = plan[urgent & plan["order_now"]].sort_values("daily_forecast", ascending=False)
    if attention.empty:
        st.info("No product is both at high risk and due for reorder.")
    else:
        view = attention[
            [
                "description",
                "category",
                "risk",
                "on_hand",
                "on_order",
                "daily_forecast",
                "suggested_quantity",
                "drivers",
            ]
        ].head(10)
        st.markdown(
            f"{len(attention)} products are at high risk or already out **and** due for reorder. The ten with the highest forecast demand:"
        )
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            column_config={
                "description": "Product",
                "category": "Category",
                "risk": "Risk",
                "on_hand": st.column_config.NumberColumn("On hand", format="localized"),
                "on_order": st.column_config.NumberColumn("On order", format="localized"),
                "daily_forecast": st.column_config.NumberColumn("Forecast per day", format="%.1f"),
                "suggested_quantity": st.column_config.NumberColumn("Suggested order", format="localized"),
                "drivers": "What raises the risk",
            },
        )
        download("Download full list", attention.drop(columns=["reason"]), "attention_list.csv")

    st.subheader("Demand over time")
    left, middle, right = st.columns([2, 2, 1])
    with left:
        start, end = date_filter("overview", weekly["week"].min(), last)
    categories = middle.multiselect(
        "Category", sorted(weekly["category"].unique()), key="overview_category", placeholder="All categories"
    )
    measure = right.selectbox("Measure", ["Units", "Revenue (£)"], key="overview_measure")
    column = "units" if measure == "Units" else "revenue"
    shown = weekly[weekly["week"].between(start, end)]
    if categories:
        shown = shown[shown["category"].isin(categories)]
    if shown.empty:
        st.info("No full trading week falls inside this period. Choose a longer one.")
        return
    totals = shown.groupby("week")[column].sum()
    chart = charts.figure(y_title=f"{measure} per week")
    charts.line(chart, totals.index, totals, measure)
    charts.show(chart, "overview_trend")
    st.caption(
        "Sales build from September to a November peak, then stop between Christmas and New Year when the shop is closed."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Category performance")
        by_category = shown.groupby("category")[column].sum().sort_values(ascending=False)
        charts.show(
            charts.bars(by_category.index, by_category, f"{measure} in the selected period"), "overview_category_bars"
        )
    with right:
        st.subheader("Stock position by risk")
        counts = plan["risk"].value_counts().reindex(charts.RISK_ORDER, fill_value=0)
        charts.show(
            charts.bars(counts.index, counts, "Products", colour=[charts.RISK_COLOURS[r] for r in counts.index]),
            "overview_risk",
        )
        backtest = {row["forecast_method"]: row for row in report("model_metrics")["policy_backtest"]}
        model, average = (
            backtest[report("model_metrics")["forecasting"]["selected"]],
            backtest["Moving average (4 weeks)"],
        )
        st.markdown(
            f"In a replay of September to December 2011, reordering from the model forecast met {model['fill_rate']:.1%} of demand with "
            f"{1 - model['average_stock_units'] / average['average_stock_units']:.0%} less average stock than reordering from a four-week average "
            f"({average['fill_rate']:.1%} of demand). Stock and delays are simulated, so read this as a comparison of methods, not a savings estimate."
        )
