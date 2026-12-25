import streamlit as st

from app import charts
from app.common import SYNTHETIC_NOTE, default_plan, header, product_filter, product_picker, stop_if_empty, table


def render() -> None:
    header("Product insights", "Everything known about one product: sales, forecast, stock and past anomalies.")
    matches = product_filter("product", table("products"))
    stop_if_empty(matches)
    sku = product_picker("Product", matches, "product_pick")
    row = default_plan().set_index("sku").loc[sku]
    weekly = table("sales_weekly").query("sku == @sku")
    daily = table("sales_daily").query("sku == @sku")
    stock = table("synthetic_inventory_weekly").query("sku == @sku")

    st.subheader(f"{row['description'].title()}")
    st.caption(f"{sku} · {row['category']} (category derived from the name)")
    columns = st.columns(5)
    columns[0].metric("Forecast per week", f"{row['daily_forecast'] * 7:,.0f}")
    columns[1].metric("On hand", f"{row['on_hand']:,.0f}")
    columns[2].metric("Days left", f"{min(row['days_remaining'], 999):,.0f}")
    columns[3].metric(
        "Stockout risk",
        row["risk"],
        f"{row['stockout_probability']:.0%} in two weeks" if row["on_hand"] > 0 else None,
        delta_color="off",
        delta_arrow="off",
    )
    columns[4].metric("Suggested order", f"{row['suggested_quantity']:,.0f}")
    st.markdown(row["reason"])

    st.markdown("**Weekly sales and forecast**")
    ahead = table("forecast_next").query("sku == @sku")
    chart = charts.figure(y_title="Units per week", legend=True)
    charts.line(chart, weekly["week"], weekly["units"], "Units sold", charts.BLUE)
    charts.band(chart, ahead["target_week"], ahead["low"], ahead["high"], "80% range")
    charts.line(chart, ahead["target_week"], ahead["forecast"], "Forecast", charts.ORANGE)
    charts.show(chart, "product_sales")

    st.markdown("**Closing stock each week (simulated)**")
    chart = charts.figure(260, y_title="Units", legend=True)
    charts.line(chart, stock["week"], stock["on_hand"], "On hand", charts.BLUE)
    empty = stock[stock["lost_units"] > 0]
    chart.add_scatter(
        x=empty["week"],
        y=empty["on_hand"],
        mode="markers",
        name="Week with unmet demand",
        marker=dict(color=charts.RISK_COLOURS["High"], size=9, symbol="x"),
        customdata=empty["lost_units"],
        hovertemplate="%{customdata:,.0f} units unmet<extra></extra>",
    )
    charts.show(chart, "product_stock")
    average_stock = stock.tail(52)["on_hand"].mean()
    sold = weekly[weekly["week"].isin(stock.tail(52)["week"])]["units"].sum() - stock.tail(52)["lost_units"].sum()
    turnover = f"{sold / average_stock:.1f} times" if average_stock > 0 else "not available"
    st.caption(f"Stock turnover over the last 52 weeks: {turnover}. {SYNTHETIC_NOTE}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Average units by month**")
        monthly = daily.set_index("date").resample("MS")["units"].sum()
        monthly = monthly[(monthly.index >= "2010-01-01") & (monthly.index < "2011-12-01")]
        by_month = monthly.groupby(monthly.index.month).mean().reindex(range(1, 13), fill_value=0)
        chart = charts.figure(260, y_title="Units")
        chart.add_bar(
            x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            y=by_month,
            marker=dict(color=charts.BLUE, cornerradius=3),
            hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
        )
        charts.show(chart, "product_months")
    with right:
        st.markdown("**Unusual weeks**")
        events = table("anomalies").query("sku == @sku").sort_values("week", ascending=False)
        if events.empty:
            st.info("No unusual weeks were found for this product.")
        else:
            st.dataframe(
                events[["week", "kind", "reason"]],
                hide_index=True,
                width="stretch",
                height=260,
                column_config={
                    "week": st.column_config.DateColumn("Week ending", format="DD MMM YYYY"),
                    "kind": "Type",
                    "reason": st.column_config.TextColumn("Why it was flagged", width="large"),
                },
            )
