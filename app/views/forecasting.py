import pandas as pd
import streamlit as st

from app import charts
from app.common import download, header, product_filter, product_picker, report, stop_if_empty, table


def render() -> None:
    selected = report("model_metrics")["forecasting"]
    header("Demand forecasting", "Expected demand for the next four weeks, by product, category or in total.")
    products = table("products")
    level = (
        st.segmented_control(
            "Forecast level", ["All products", "Category", "Product"], default="Product", key="forecast_level"
        )
        or "Product"
    )

    if level == "Product":
        matches = product_filter("forecast", products)
        stop_if_empty(matches)
        sku = product_picker("Product", matches, "forecast_product")
        skus, name = [sku], products.set_index("sku").loc[sku, "description"].title()
    elif level == "Category":
        name = st.selectbox("Category", sorted(products["category"].unique()), key="forecast_category_pick")
        skus = products[products["category"] == name]["sku"].tolist()
    else:
        skus, name = products["sku"].tolist(), "All tracked products"

    weeks = st.slider("Weeks of history to show", 13, 104, 52, key="forecast_history")
    history = table("sales_weekly").query("sku in @skus").groupby("week")["units"].sum().tail(weeks)
    ahead = table("forecast_next").query("sku in @skus")
    forecast = ahead.groupby("target_week")[["forecast", "low", "high"]].sum()
    backtest = table("forecast_backtest")
    past = backtest[
        (backtest["model"] == selected["selected"])
        & (backtest["split"] == "test")
        & (backtest["horizon"] == 1)
        & backtest["sku"].isin(skus)
    ]
    past = past.groupby("target_week")["predicted"].sum()
    past = past[past.index >= history.index.min()]

    st.subheader(name)
    columns = st.columns(3)
    total, recent = forecast["forecast"].sum(), history.tail(4).sum()
    columns[0].metric(
        "Forecast, next 4 weeks",
        f"{total:,.0f} units",
        f"{total / recent - 1:+.0%} on the last 4 weeks" if recent else None,
    )
    columns[1].metric("Sold, last 4 weeks", f"{recent:,.0f} units")
    if len(skus) == 1:
        first = forecast.iloc[0]
        columns[2].metric(
            "Likely range next week",
            f"{first['low']:,.0f} to {first['high']:,.0f}",
            help="80% range, based on past forecast errors.",
        )
    else:
        columns[2].metric("Products included", f"{len(skus):,}")

    chart = charts.figure(400, y_title="Units per week", legend=True)
    charts.line(chart, history.index, history, "Actual", charts.BLUE)
    if len(past):
        charts.line(chart, past.index, past, "Forecast made one week earlier (test period)", charts.GREY, "dot")
    joined = pd.concat([history.tail(1).rename("forecast"), forecast["forecast"]])
    if len(skus) == 1:
        charts.band(chart, forecast.index, forecast["low"], forecast["high"], "80% range")
    charts.line(chart, joined.index, joined, "Forecast", charts.ORANGE)
    charts.show(chart, "forecast_chart")
    if len(skus) > 1:
        st.caption(
            "Ranges are shown for single products only. Product ranges cannot be added together, because errors partly cancel out."
        )
    st.caption(
        "The final two weeks of the forecast cover the Christmas run-down and closure. Only one earlier Christmas exists in the data, so treat them with extra care."
    )

    st.subheader("Forecast detail")
    detail = ahead.merge(products, on="sku")[
        ["sku", "description", "category", "target_week", "forecast", "low", "high"]
    ]
    st.dataframe(
        detail,
        hide_index=True,
        width="stretch",
        column_config={
            "sku": "Code",
            "description": "Product",
            "category": "Category",
            "target_week": st.column_config.DateColumn("Week ending", format="DD MMM YYYY"),
            "forecast": st.column_config.NumberColumn("Forecast", format="%.0f"),
            "low": st.column_config.NumberColumn("Low", format="%.0f"),
            "high": st.column_config.NumberColumn("High", format="%.0f"),
        },
    )
    download("Download forecast", detail, "forecast.csv")
    st.caption(f"Model: {selected['selected']}. See Model performance for how it was chosen and how accurate it is.")
