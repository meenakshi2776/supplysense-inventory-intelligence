import pandas as pd
import streamlit as st

from app import charts
from app.common import date_filter, download, header, product_filter, product_picker, report, stop_if_empty, table


def render() -> None:
    header(
        "Anomaly detection",
        "Weeks when a product sold far outside its own normal range, and unusual stock write-offs. Both use real records.",
    )
    metrics = report("anomaly_metrics")
    demand, stock = st.tabs(["Demand", "Stock write-offs"])
    products = table("products")
    with demand:
        events = table("anomalies").merge(products, on="sku")
        first, second = st.columns([1, 1])
        with first:
            start, end = date_filter(
                "anomaly",
                events["week"].min(),
                events["week"].max(),
                start=events["week"].max() - pd.Timedelta(weeks=12),
            )
        kinds = second.multiselect("Type", sorted(events["kind"].unique()), key="anomaly_kind", placeholder="All types")
        events = product_filter("anomaly", events[events["week"].between(start, end)])
        if kinds:
            events = events[events["kind"].isin(kinds)]
        stop_if_empty(events, "Nothing unusual was found for these filters. Try a longer period.")
        events = events.assign(size=(events["units"] - events["typical_units"]).abs()).sort_values(
            "size", ascending=False
        )

        counts = events["kind"].value_counts()
        charts.show(charts.bars(counts.index, counts, "Flagged product-weeks"), "anomaly_kinds")
        view = events[["week", "description", "kind", "units", "typical_units", "reason", "detected_by"]]
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=380,
            column_config={
                "week": st.column_config.DateColumn("Week ending", format="DD MMM YYYY"),
                "description": "Product",
                "kind": "Type",
                "units": st.column_config.NumberColumn("Units", format="localized"),
                "typical_units": st.column_config.NumberColumn("Typical", format="%.0f"),
                "reason": st.column_config.TextColumn("Why it was flagged", width="large"),
                "detected_by": "Detected by",
            },
        )
        download("Download flagged weeks", view, "demand_anomalies.csv")

        sku = product_picker("See a flagged product over time", events, "anomaly_product")
        history = table("sales_weekly").query("sku == @sku")
        flagged = table("anomalies").query("sku == @sku")
        chart = charts.figure(y_title="Units per week", legend=True)
        charts.line(chart, history["week"], history["units"], "Units sold", charts.BLUE)
        chart.add_scatter(
            x=flagged["week"],
            y=flagged["units"],
            mode="markers",
            name="Flagged",
            marker=dict(color=charts.ORANGE, size=10, line=dict(color="white", width=2)),
            customdata=flagged["kind"],
            hovertemplate="%{customdata}<extra></extra>",
        )
        charts.show(chart, "anomaly_series")

        with st.expander("How well does this work?"):
            st.markdown(
                "Nobody has labelled which weeks were truly unusual, so accuracy cannot be measured directly. As a check, known anomalies were planted in the data "
                "and the detector was run again. Demand here swings a lot from week to week, so a tripling is often within normal range and is mostly not flagged."
            )
            planted = {
                "3x surge": "3 times normal",
                "5x surge": "5 times normal",
                "10x surge": "10 times normal",
                "Demand stops": "Demand stops",
            }
            st.dataframe(
                [
                    {
                        "Planted change": planted[r["injected"]],
                        "Planted": r["planted"],
                        "Found": f"{r['found_either']:.0%}",
                        "By z-score": f"{r['found_z_score']:.0%}",
                        "By Isolation Forest": f"{r['found_isolation_forest']:.0%}",
                    }
                    for r in metrics["injection_test"]
                ],
                hide_index=True,
            )
    with stock:
        st.markdown(
            "The source data includes zero-price rows with no customer. Staff used them to remove damaged, missing or miscounted stock, and many carry a short note."
        )
        losses = product_filter("writeoff", table("write_offs").dropna(subset=["description"]))
        if losses.empty:
            st.info("No write-offs match these filters.")
            return
        left, right = st.columns(2)
        by_reason = losses.groupby("reason")["units_removed"].sum().sort_values(ascending=False)
        with left:
            st.markdown("**Units removed by reason**")
            charts.show(charts.bars(by_reason.index, by_reason, "Units"), "writeoff_reasons")
        with right:
            st.markdown("**Units removed by month**")
            monthly = losses.set_index("date").resample("MS")["units_removed"].sum()
            chart = charts.figure(210, y_title="Units")
            chart.add_bar(
                x=monthly.index,
                y=monthly,
                marker_color=charts.BLUE,
                hovertemplate="%{x|%b %Y}: %{y:,.0f}<extra></extra>",
            )
            charts.show(chart, "writeoff_months")
        only = st.toggle("Show only unusually large write-offs", value=True, key="writeoff_only")
        shown = losses[losses["unusual"]] if only else losses
        view = shown[["date", "sku", "description", "units_removed", "weeks_of_sales", "reason", "note"]]
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=360,
            column_config={
                "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                "sku": "Code",
                "description": "Product",
                "units_removed": st.column_config.NumberColumn("Units removed", format="localized"),
                "weeks_of_sales": st.column_config.NumberColumn(
                    "Weeks of sales", format="%.1f", help="Blank for products outside the 600 tracked"
                ),
                "reason": "Reason (derived)",
                "note": "Original note",
            },
        )
        download("Download write-offs", view, "write_offs.csv")
        st.caption(
            "A write-off is marked unusual when it removes at least one week of normal sales, or is far larger than most write-offs. Reasons are grouped from the free-text notes by keyword."
        )
