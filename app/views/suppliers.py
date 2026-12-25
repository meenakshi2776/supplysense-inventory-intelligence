import streamlit as st

from app import charts
from app.common import date_filter, download, header, report, stop_if_empty, table
from src.analytics.suppliers import scorecard
from src.settings import load_config


def render() -> None:
    header("Supplier analytics", "Delivery reliability and lead times, measured on real purchase records.")
    st.info(
        "These suppliers are **not** the retailer's. The sales data names no suppliers, so this page uses a separate public dataset: USAID health-commodity deliveries, "
        "2006 to 2015. It shows the method on real delivery dates and says nothing about any company's performance today."
    )
    settings = load_config()["supplier"]
    deliveries = table("supplier_deliveries")
    left, middle, right = st.columns([2, 2, 2])
    with left:
        start, end = date_filter("supplier", deliveries["delivered"].min(), deliveries["delivered"].max())
    groups = middle.multiselect(
        "Product group", sorted(deliveries["product_group"].unique()), key="supplier_group", placeholder="All groups"
    )
    search = right.text_input("Search suppliers", key="supplier_search", placeholder="Supplier name")
    shown = deliveries[deliveries["delivered"].between(start, end)]
    if groups:
        shown = shown[shown["product_group"].isin(groups)]
    if search.strip():
        shown = shown[shown["vendor"].str.contains(search.strip(), case=False, regex=False)]
    stop_if_empty(shown, "No deliveries match these filters.")

    scores = scorecard(shown, settings)
    late = shown["days_late"] > settings["late_tolerance_days"]
    columns = st.columns(4)
    columns[0].metric("Delivery lines", f"{len(shown):,}")
    columns[1].metric("Delivered on time", f"{1 - late.mean():.1%}")
    columns[2].metric(
        "Median lead time",
        f"{shown['lead_days'].median():.0f} days" if shown["lead_days"].notna().any() else "Not recorded",
    )
    columns[3].metric(
        "Average delay when late", f"{shown.loc[late, 'days_late'].mean():.0f} days" if late.any() else "None late"
    )

    enough = scores[scores["enough_data"]]
    if enough.empty:
        st.info(
            f"No supplier has at least {settings['min_deliveries']} deliveries in this selection, so none can be scored fairly."
        )
        return
    st.subheader("Supplier scorecard")
    view = enough.sort_values("reliability_score")[
        [
            "vendor",
            "risk",
            "reliability_score",
            "deliveries",
            "on_time_rate",
            "on_time_low",
            "on_time_high",
            "average_lead_days",
            "lead_day_sd",
            "p90_days_late",
        ]
    ]
    percent = lambda title, note=None: st.column_config.NumberColumn(title, format="percent", help=note)  # noqa: E731
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "vendor": "Supplier",
            "risk": "Risk indicator",
            "reliability_score": st.column_config.ProgressColumn(
                "Reliability score", min_value=0, max_value=100, format="%.0f"
            ),
            "deliveries": "Deliveries",
            "on_time_rate": percent("On time"),
            "on_time_low": percent("On time, low", "Lower end of the 95% interval"),
            "on_time_high": percent("On time, high", "Upper end of the 95% interval"),
            "average_lead_days": st.column_config.NumberColumn("Average lead time", format="%.0f days"),
            "lead_day_sd": st.column_config.NumberColumn("Lead time spread", format="%.0f days"),
            "p90_days_late": st.column_config.NumberColumn("Late days, 90th percentile", format="%.0f"),
        },
    )
    download("Download scorecard", scores, "supplier_scorecard.csv")
    weights = settings["weights"]
    st.caption(
        f"Score: {weights['on_time']:.0%} on-time rate, {weights['lateness']:.0%} severity of delays, {weights['lead_time_consistency']:.0%} lead-time consistency. "
        f"The weights are a judgement, not learned. Suppliers with fewer than {settings['min_deliveries']} deliveries are left out ({len(scores) - len(enough)} here)."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Lead time by supplier")
        top = enough.dropna(subset=["median_lead_days"]).nlargest(10, "deliveries")
        chart = charts.figure(380, x_title="Days from purchase order to delivery")
        for vendor in top["vendor"]:
            values = shown.loc[shown["vendor"] == vendor, "lead_days"].dropna()
            chart.add_box(
                x=values,
                name=vendor.split(" (")[0][:28],
                marker_color=charts.BLUE,
                line_width=1.5,
                boxpoints=False,
                fillcolor="rgba(37,125,224,0.15)",
            )
        chart.update_xaxes(showgrid=True, gridcolor=charts.GRID)
        chart.update_yaxes(autorange="reversed", showgrid=False)
        charts.show(chart, "supplier_lead")
    with right:
        st.subheader("On-time delivery by year")
        yearly = shown.assign(on_time=~late).groupby(shown["delivered"].dt.year)["on_time"].agg(["mean", "size"])
        yearly = yearly[yearly["size"] >= settings["min_deliveries"]]
        chart = charts.figure(380, y_title="On time")
        charts.line(chart, yearly.index, yearly["mean"], "On time", hover="%{y:.1%}")
        chart.update_yaxes(tickformat=".0%")
        chart.update_xaxes(dtick=1)
        charts.show(chart, "supplier_year")
    skipped = next(r["rows"] for r in report("data_quality")["supplier_log"] if r["step"].startswith("Warehouse"))
    st.caption(
        f"{skipped:,} lines shipped from a regional warehouse are excluded, because they record the warehouse rather than the manufacturer."
    )
