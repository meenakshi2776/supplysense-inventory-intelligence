import streamlit as st

from app.common import SYNTHETIC_NOTE, download, header, product_filter, product_picker, recommendations, stop_if_empty
from src.optimisation.policy import z_score
from src.settings import load_config


def render() -> None:
    policy = load_config()["inventory_policy"]
    header(
        "Reorder recommendations", "How much to order, when, and why. Change the assumptions to see the plan update."
    )
    st.caption(SYNTHETIC_NOTE)
    left, middle, right = st.columns(3)
    service = left.slider(
        "Target service level",
        80,
        99,
        int(policy["service_level"] * 100),
        format="%d%%",
        key="reorder_service",
        help="Chance of getting through one replenishment cycle without running out. Higher means more safety stock.",
    )
    cover = middle.slider(
        "Days of demand per order",
        7,
        56,
        policy["cycle_cover_days"],
        7,
        key="reorder_cover",
        help="Larger orders are less frequent but tie up more stock.",
    )
    delay = right.slider(
        "Extra supplier lead time (days)",
        0,
        21,
        0,
        key="reorder_delay",
        help="Test what happens if every supplier slows down.",
    )
    plan = product_filter("reorder", recommendations(service / 100, cover, delay))
    stop_if_empty(plan)

    orders = plan[plan["suggested_quantity"] > 0].sort_values(
        "stockout_probability", ascending=False, na_position="first"
    )
    columns = st.columns(3)
    columns[0].metric("Products to order", f"{len(orders)} of {len(plan)}")
    columns[1].metric("Units to order", f"{orders['suggested_quantity'].sum():,.0f}")
    columns[2].metric(
        "Safety stock held",
        f"{plan['safety_stock'].sum():,.0f} units",
        help="Sum of safety stock across the selection.",
    )

    only = st.toggle("Show only products to order now", value=True, key="reorder_only")
    shown = orders if only else plan
    if shown.empty:
        st.info(
            "Every product in this selection has enough stock and open orders. Turn the switch off to see them all."
        )
    else:
        view = shown[
            [
                "sku",
                "description",
                "category",
                "risk",
                "suggested_quantity",
                "on_hand",
                "on_order",
                "reorder_point",
                "safety_stock",
                "days_remaining",
                "lead_days",
            ]
        ].copy()
        view["days_remaining"] = view["days_remaining"].clip(upper=999)
        number = lambda title: st.column_config.NumberColumn(title, format="localized")  # noqa: E731
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=400,
            column_config={
                "sku": "Code",
                "description": "Product",
                "category": "Category",
                "risk": "Stockout risk",
                "suggested_quantity": number("Suggested order"),
                "on_hand": number("On hand"),
                "on_order": number("On order"),
                "reorder_point": number("Reorder point"),
                "safety_stock": number("Safety stock"),
                "days_remaining": st.column_config.NumberColumn("Days left", format="%.0f"),
                "lead_days": st.column_config.NumberColumn("Lead time (days)", format="%d"),
            },
        )
        download("Download reorder plan", shown.drop(columns=["drivers"]), "reorder_plan.csv")

        st.subheader("Why this recommendation")
        sku = product_picker("Product", shown, "reorder_product")
        row = plan.set_index("sku").loc[sku]
        st.markdown(row["reason"])

    with st.expander("Formulas and assumptions"):
        st.markdown(f"""
| Quantity | Formula |
|---|---|
| Protection period, *P* | lead time + {policy["review_days"]}-day review |
| Safety stock | *z* × √(*P* × *s*² + *d*² × *s*ₗ²) |
| Reorder point | forecast demand over *P* + safety stock |
| Order quantity | reorder point + {cover} days of demand − (on hand + on order), rounded up to a full pack |

*z* is {z_score(service / 100):.2f} at a {service}% service level. *d* is forecast demand per day. *s* is the daily forecast error, from weeks the model had not seen.
*sₗ* is the spread of lead time, assumed to be {policy["lead_time_sd_days"]:.0f} days.

The formula assumes forecast errors are roughly normal and independent from day to day. Real errors here have a longer upper tail because of wholesale orders, so
actual service can fall short of the target. The data has no purchase cost, order cost or storage limit, so quantities are not cost-optimised.""")
