import streamlit as st

from app import charts
from app.common import SYNTHETIC_NOTE, default_plan, download, header, product_filter, report, stop_if_empty, table


def render() -> None:
    header(
        "Inventory risk monitor",
        "Products likely to run out within two weeks, and products holding far more than they sell.",
    )
    st.caption(SYNTHETIC_NOTE)
    plan = product_filter("risk", default_plan())
    stop_if_empty(plan)
    model = report("model_metrics")["stockout"]

    columns = st.columns(4)
    for column, level in zip(columns, charts.RISK_ORDER, strict=True):
        column.metric(
            "Low risk" if level == "Low" else f"{level} risk" if level != "Out of stock" else level,
            int((plan["risk"] == level).sum()),
        )

    running_out, too_much, history = st.tabs(["Running out", "Overstock", "Stockout history"])
    with running_out:
        levels = st.multiselect(
            "Risk level", charts.RISK_ORDER, default=["Out of stock", "High", "Medium"], key="risk_levels"
        )
        shown = plan[plan["risk"].isin(levels)].sort_values(
            "stockout_probability", ascending=False, na_position="first"
        )
        if shown.empty:
            st.info("No products at the chosen risk levels.")
        else:
            view = shown[
                [
                    "sku",
                    "description",
                    "category",
                    "risk",
                    "stockout_probability",
                    "on_hand",
                    "on_order",
                    "days_remaining",
                    "days_to_next_receipt",
                    "drivers",
                ]
            ].copy()
            view["days_remaining"] = view["days_remaining"].clip(upper=999)
            view["days_to_next_receipt"] = view["days_to_next_receipt"].where(view["days_to_next_receipt"] < 99)
            st.dataframe(
                view,
                hide_index=True,
                width="stretch",
                height=430,
                column_config={
                    "sku": "Code",
                    "description": "Product",
                    "category": "Category",
                    "risk": "Risk",
                    "stockout_probability": st.column_config.ProgressColumn(
                        "Chance of running out", min_value=0, max_value=1, format="percent"
                    ),
                    "on_hand": st.column_config.NumberColumn("On hand", format="localized"),
                    "on_order": st.column_config.NumberColumn("On order", format="localized"),
                    "days_remaining": st.column_config.NumberColumn("Days left", format="%.0f"),
                    "days_to_next_receipt": st.column_config.NumberColumn("Next delivery (days)", format="%d"),
                    "drivers": st.column_config.TextColumn("What raises the risk", width="large"),
                },
            )
            download("Download risk list", view, "stockout_risk.csv")
        test = next(r for r in model["scores"] if r["model"] == model["selected"] and r["split"] == "test")
        st.caption(
            f"Medium risk starts at a {model['threshold']:.0%} chance. The threshold is set low on purpose: in testing it caught {test['recall']:.0%} of stockouts, "
            f"and {test['precision']:.0%} of alerts turned out to be real. Use it as a list to review, not as an automatic order trigger."
        )
    with too_much:
        over = plan[plan["overstocked"]].sort_values("overstock_units", ascending=False)
        if over.empty:
            st.info("No product in this selection holds more than 120 days of forecast demand.")
        else:
            st.markdown(
                f"{len(over)} products hold more than 120 days of forecast demand. Excess is the quantity above that level."
            )
            view = over[["sku", "description", "category", "position", "position_days", "overstock_units"]].copy()
            view["position_days"] = view["position_days"].clip(upper=999)
            st.dataframe(
                view,
                hide_index=True,
                width="stretch",
                height=430,
                column_config={
                    "sku": "Code",
                    "description": "Product",
                    "category": "Category",
                    "position": st.column_config.NumberColumn("Stock and open orders", format="localized"),
                    "position_days": st.column_config.NumberColumn(
                        "Days of demand", format="%.0f", help="Shown up to 999"
                    ),
                    "overstock_units": st.column_config.NumberColumn("Excess units", format="localized"),
                },
            )
            download("Download overstock list", view, "overstock.csv")
            st.caption(
                "The forecast window includes the Christmas closure, when demand falls sharply, so more products look overstocked now than in a normal month."
            )
    with history:
        stock = table("synthetic_inventory_weekly")
        stock = stock[stock["sku"].isin(plan["sku"])]
        share = stock.assign(out=stock["lost_units"] > 0).groupby("week")["out"].mean()
        chart = charts.figure(y_title="Share of products")
        charts.line(chart, share.index, share, "Products with unmet demand", hover="%{y:.0%}")
        chart.update_yaxes(tickformat=".0%", rangemode="tozero")
        charts.show(chart, "risk_history")
        st.caption(
            "Share of products with at least one day of unmet demand in the week. These stockouts come from the stock simulation replayed over real demand."
        )
