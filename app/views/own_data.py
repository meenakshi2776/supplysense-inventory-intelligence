import pandas as pd
import streamlit as st

from app import charts
from app.common import download, header, table
from src.live.connect import DataProblem, read_file, read_sheet
from src.live.forecast import forecast, recent_changes, shortage_chance
from src.live.prepare import clean_sales, clean_stock, guess_column, weekly_matrix
from src.optimisation.policy import explain, recommend
from src.settings import load_config

UPLOAD, SHEET, SAMPLE = "Upload files", "Google Sheet (live)", "Try sample data"
REFRESH_MINUTES = 5
NONE = "Not in my data"


def sample_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Twelve products from the demo data, in the layout a small shop would have."""
    names = table("products").set_index("sku")["description"].str.title()
    daily = table("sales_daily")
    recent = daily[daily["date"] > daily["date"].max() - pd.Timedelta(weeks=70)]
    top = recent.groupby("sku")["units"].sum().nlargest(12).index
    sales = recent[recent["sku"].isin(top)]
    sales = pd.DataFrame(
        {
            "Date": sales["date"].dt.strftime("%Y-%m-%d"),
            "Product": sales["sku"].map(names),
            "Quantity": sales["units"].astype(int),
        }
    )
    stock = table("stockout_current").merge(table("synthetic_parameters"), on="sku")
    stock = stock[stock["sku"].isin(top)]
    stock = pd.DataFrame(
        {
            "Product": stock["sku"].map(names),
            "Stock on hand": stock["on_hand"].astype(int),
            "On order": stock["on_order"].astype(int),
            "Lead time days": stock["planned_lead_days"],
            "Pack size": stock["pack_size"],
        }
    )
    return sales.sort_values("Date").reset_index(drop=True), stock.reset_index(drop=True)


def load_sheet(link: str, slot: str) -> pd.DataFrame:
    """Read a sheet at most once every few minutes. Kept per visitor, never shared between them."""
    saved = st.session_state.get(slot)
    now = pd.Timestamp.now(tz="UTC")
    # Slightly under the refresh interval, so each timed refresh really does read the sheet again.
    if not saved or saved["link"] != link or now - saved["read"] > pd.Timedelta(minutes=REFRESH_MINUTES - 0.5):
        saved = {"link": link, "read": now, "table": read_sheet(link)}
        st.session_state[slot] = saved
    return saved["table"]


def choose_source(source: str) -> tuple[pd.DataFrame, pd.DataFrame | None] | None:
    if source == SAMPLE:
        return sample_tables()
    if source == UPLOAD:
        left, right = st.columns(2)
        sales = left.file_uploader("Sales history (required)", ["csv", "xlsx"], key="own_sales_file")
        stock = right.file_uploader("Current stock (optional)", ["csv", "xlsx"], key="own_stock_file")
        st.caption("Files are processed in memory for this session. The app does not save them.")
        if sales is None:
            return None
        return read_file(sales.getvalue(), sales.name), read_file(stock.getvalue(), stock.name) if stock else None
    sales_link = st.text_input(
        "Link to the sales sheet", key="own_sales_link", placeholder="https://docs.google.com/spreadsheets/d/..."
    )
    stock_link = st.text_input(
        "Link to the stock sheet (optional)",
        key="own_stock_link",
        help="Can be another tab of the same file. Open that tab and copy the link from the address bar.",
    )
    st.caption(
        "In Google Sheets, choose Share, then 'Anyone with the link' as Viewer. **Anyone who gets that link can read the sheet**, so leave out customer names, phone numbers and prices you want to keep private."
    )
    if not sales_link.strip():
        return None
    return load_sheet(sales_link, "own_sales_sheet"), load_sheet(
        stock_link, "own_stock_sheet"
    ) if stock_link.strip() else None


def match_columns(data: pd.DataFrame, roles: dict[str, str], optional: set[str], prefix: str) -> dict[str, str | None]:
    """Let the user confirm which column holds what, starting from a guess."""
    names, chosen = list(data.columns), {}
    for box, (role, label) in zip(st.columns(len(roles)), roles.items(), strict=True):
        options = [NONE, *names] if role in optional else names
        guess = guess_column(names, role)
        # The key includes the columns, so a new file starts from a fresh guess.
        value = box.selectbox(
            label, options, index=options.index(guess) if guess else 0, key=f"{prefix}_{role}_{hash(tuple(names))}"
        )
        chosen[role] = None if value == NONE else value
    return chosen


def render() -> None:
    header(
        "Use your own data",
        "Forecast your sales and plan your orders from your own records. You need product sales by date. Adding current stock gives you order quantities.",
    )
    source = (
        st.segmented_control("Where is your data?", [UPLOAD, SHEET, SAMPLE], default=UPLOAD, key="own_source") or UPLOAD
    )
    with st.expander("What the data should look like"):
        sales, stock = sample_tables()
        left, right = st.columns(2)
        with left:
            st.markdown("**Sales history:** one row per sale or per day. At least 8 weeks; a year or more is better.")
            st.dataframe(sales.head(4), hide_index=True, width="stretch")
            download("Download sales example", sales, "example_sales.csv")
        with right:
            st.markdown("**Current stock:** one row per product. Only the first two columns are required.")
            st.dataframe(stock.head(4), hide_index=True, width="stretch")
            download("Download stock example", stock, "example_stock.csv")
        st.caption(
            "Column names can differ. You choose which is which after loading. Product names must match between the two."
        )

    # Only a linked sheet can change by itself, so only that source refreshes on a timer.
    st.fragment(analyse, run_every=f"{REFRESH_MINUTES}m" if source == SHEET else None)(source)


def analyse(source: str) -> None:
    try:
        loaded = choose_source(source)
        if loaded is None:
            st.info("Add your sales data to begin, or choose 'Try sample data' to see how it works.")
            return
        show_results(source, *loaded)
    except DataProblem as problem:
        st.error(str(problem))


def show_results(source: str, sales_table: pd.DataFrame, stock_table: pd.DataFrame | None) -> None:
    policy = load_config()["inventory_policy"]
    if source == SHEET:
        left, right = st.columns([4, 1], vertical_alignment="center")
        read = st.session_state["own_sales_sheet"]["read"]
        left.caption(
            f"Sheet last read at {read:%H:%M} UTC on {read:%d %b %Y}. It is read again every {REFRESH_MINUTES} minutes while this page is open."
        )
        if right.button("Read again now", key="own_refresh"):
            st.session_state.pop("own_sales_sheet", None)
            st.session_state.pop("own_stock_sheet", None)
            st.rerun(scope="fragment")
    elif source == SAMPLE:
        st.caption("Sample: real sales from the demo retailer with simulated stock.")

    with st.expander("Columns and settings", expanded=source != SAMPLE):
        columns = match_columns(
            sales_table, {"date": "Sale date", "product": "Product", "quantity": "Quantity sold"}, set(), "own_sales"
        )
        stock_columns = None
        if stock_table is not None:
            stock_columns = match_columns(
                stock_table,
                {
                    "product": "Product (stock table)",
                    "on_hand": "Stock on hand",
                    "on_order": "On order",
                    "lead_days": "Lead time (days)",
                    "pack_size": "Pack size",
                },
                {"on_order", "lead_days", "pack_size"},
                "own_stock",
            )
        first, second, third, fourth = st.columns(4)
        order = first.selectbox(
            "Date order", ["Day first (25/12/2026)", "Month first (12/25/2026)"], key="own_date_order"
        )
        lead = second.number_input(
            "Usual lead time (days)", 1, 180, 7, key="own_lead", help="Used where the stock table has no lead time."
        )
        service = third.slider("Target service level", 80, 99, 95, format="%d%%", key="own_service")
        cover = fourth.slider("Days of demand per order", 7, 84, 28, 7, key="own_cover")

    sales, notes = clean_sales(
        sales_table, columns, order.startswith("Day"), pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    )
    matrix = weekly_matrix(sales)
    ahead, error, scores, method = forecast(matrix, load_config()["forecasting"]["max_abs_bias"])
    names = sales.drop_duplicates("key", keep="last").set_index("key")["product"]
    result = pd.DataFrame(
        {
            "product": names.reindex(matrix.index),
            "weekly_error_rmse": error,
            "next_4_weeks": ahead.sum(axis=1),
            "last_4_weeks": matrix.iloc[:, -4:].sum(axis=1),
        }
    )

    plan = None
    if stock_table is not None:
        stock, stock_notes = clean_stock(stock_table, stock_columns, int(lead))
        notes += stock_notes
        plan = result.reset_index().merge(stock, on="key")
        unmatched = len(result) - len(plan)
        if plan.empty:
            raise DataProblem(
                "No product names match between the sales and stock tables. Check that both use the same names or codes."
            )
        if unmatched:
            notes.append(
                f"{unmatched:,} products sold have no stock record, so they get a forecast but no order suggestion"
            )
        plan = recommend(
            plan,
            ahead.loc[plan["key"]].to_numpy(),
            service / 100,
            policy["review_days"],
            cover,
            policy["lead_time_sd_days"],
            policy["overstock_days"],
        )
        plan["shortage_chance"] = shortage_chance(plan, policy["lead_time_sd_days"])

    last = matrix.columns[-1]
    age = (pd.Timestamp.now().normalize() - last).days
    if source != SAMPLE and age > 14:
        st.warning(
            f"The latest sale is from {last:%d %B %Y}, {age} days ago. Forecasts start from that date, so add recent sales before ordering."
        )
    if notes:
        with st.expander(f"Data notes ({len(notes)})"):
            st.markdown("\n".join(f"- {note}." for note in notes))

    tested = scores.set_index("method").loc[method]
    tiles = st.columns(4)
    tiles[0].metric("Products", f"{len(result):,}")
    tiles[1].metric("Forecast, next 4 weeks", f"{result['next_4_weeks'].sum():,.0f} units")
    tiles[2].metric(
        "Products to order now", f"{(plan['suggested_quantity'] > 0).sum():,}" if plan is not None else "Add stock"
    )
    tiles[3].metric(
        "Forecast error (WAPE)",
        f"{tested['wape']:.0%}" if pd.notna(tested["wape"]) else "Not available",
        help="Measured on your own past weeks. Total error divided by total sales; lower is better.",
    )

    if plan is not None:
        show_plan(plan, service / 100, policy["review_days"])
    show_forecast(matrix, ahead, result)

    changes = recent_changes(matrix, load_config()["anomaly"]["robust_z"], 5)
    st.subheader("Unusual last week")
    if changes.empty:
        st.info("No product sold far outside its normal range in the latest week.")
    else:
        changes["product"] = changes["key"].map(names)
        st.dataframe(
            changes[["product", "change", "latest", "typical"]],
            hide_index=True,
            width="stretch",
            column_config={
                "product": "Product",
                "change": "What changed",
                "latest": st.column_config.NumberColumn("Latest week", format="%.0f"),
                "typical": st.column_config.NumberColumn("Typical week", format="%.0f"),
            },
        )

    with st.expander("How the forecast was chosen, and what it cannot do"):
        st.markdown(
            f"Each method below was tested on your own recent weeks, using only sales known at the time. **{method}** had the lowest error without badly missing total sales."
        )
        st.dataframe(
            scores,
            hide_index=True,
            column_config={
                "method": "Method",
                "wape": st.column_config.NumberColumn("Error (WAPE)", format="percent"),
                "bias": st.column_config.NumberColumn("Bias", format="percent"),
            },
        )
        st.markdown(
            "- The project's XGBoost model is not used here. It learned from one UK gift shop and would not suit other businesses.\n"
            "- Promotions, festivals, price changes and weather are not known to the forecast. Adjust for them yourself.\n"
            "- Recorded sales are not full demand if you ran out of stock.\n"
            "- Suggestions ignore cost, shelf life and storage space. Check them before you order."
        )


def show_plan(plan: pd.DataFrame, service: float, review_days: int) -> None:
    st.subheader("What to order")
    plan = plan.sort_values("shortage_chance", ascending=False)
    if not (plan["suggested_quantity"] > 0).any():
        st.success("Every product has enough stock and open orders for now.")
    view = plan[
        [
            "product",
            "suggested_quantity",
            "shortage_chance",
            "on_hand",
            "on_order",
            "days_remaining",
            "reorder_point",
            "safety_stock",
            "lead_days",
        ]
    ].copy()
    view["days_remaining"] = view["days_remaining"].clip(upper=999)
    number = lambda title: st.column_config.NumberColumn(title, format="localized")
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "product": "Product",
            "suggested_quantity": number("Suggested order"),
            "shortage_chance": st.column_config.ProgressColumn(
                "Chance of running short",
                min_value=0,
                max_value=1,
                format="percent",
                help="Chance that demand during the lead time exceeds stock on hand and on order",
            ),
            "on_hand": number("On hand"),
            "on_order": number("On order"),
            "days_remaining": st.column_config.NumberColumn("Days left", format="%.0f"),
            "reorder_point": number("Reorder point"),
            "safety_stock": number("Safety stock"),
            "lead_days": st.column_config.NumberColumn("Lead time (days)", format="%.0f"),
        },
    )
    download("Download order plan", view, "my_order_plan.csv")
    named = plan.set_index("key")
    pick = st.selectbox(
        "Explain a suggestion", named.index, format_func=lambda key: named.loc[key, "product"], key="own_explain"
    )
    st.markdown(explain(named.loc[pick], service, review_days))


def show_forecast(matrix: pd.DataFrame, ahead: pd.DataFrame, result: pd.DataFrame) -> None:
    st.subheader("Sales forecast")
    ranked = result.sort_values("last_4_weeks", ascending=False)
    everything = "All products"
    pick = st.selectbox(
        "Product",
        [everything, *ranked.index],
        format_func=lambda key: everything if key == everything else ranked.loc[key, "product"],
        key="own_product",
    )
    history = matrix.sum() if pick == everything else matrix.loc[pick].dropna()
    future = ahead.sum() if pick == everything else ahead.loc[pick]
    history = history.tail(78)
    chart = charts.figure(340, y_title="Units per week", legend=True)
    charts.line(chart, history.index, history, "Sold", charts.BLUE)
    joined = pd.concat([history.tail(1), future])
    charts.line(chart, joined.index, joined, "Forecast", charts.ORANGE)
    chart.update_yaxes(rangemode="tozero")
    charts.show(chart, "own_forecast")
    detail = ranked[["product"]].join(ahead.rename(columns=lambda week: f"Week to {week:%d %b %Y}").round(1))
    download("Download forecast", detail, "my_forecast.csv")
