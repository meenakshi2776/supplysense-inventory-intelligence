"""SupplySense: Streamlit entry point. Run with `streamlit run app.py`."""

import streamlit as st

from app.common import sidebar_notes, stop_if_not_built
from app.views import (
    anomalies,
    forecasting,
    methodology,
    overview,
    own_data,
    performance,
    product,
    reorder,
    risk,
    suppliers,
)
from src.settings import ROOT

st.set_page_config(page_title="SupplySense", page_icon=":material/inventory_2:", layout="wide")
stop_if_not_built()
st.logo(str(ROOT / "app" / "assets" / "wordmark.svg"), size="large")

navigation = st.navigation(
    {
        "Your business": [
            st.Page(own_data.render, title="Use your own data", icon=":material/upload_file:", url_path="your-data"),
        ],
        "Demo: monitor": [
            st.Page(
                overview.render,
                title="Executive overview",
                icon=":material/dashboard:",
                url_path="overview",
                default=True,
            ),
            st.Page(risk.render, title="Inventory risk monitor", icon=":material/warning:", url_path="risk"),
            st.Page(anomalies.render, title="Anomaly detection", icon=":material/troubleshoot:", url_path="anomalies"),
        ],
        "Demo: plan": [
            st.Page(
                forecasting.render, title="Demand forecasting", icon=":material/show_chart:", url_path="forecasting"
            ),
            st.Page(
                reorder.render, title="Reorder recommendations", icon=":material/shopping_cart:", url_path="reorder"
            ),
            st.Page(product.render, title="Product insights", icon=":material/category:", url_path="product"),
        ],
        "Demo: evaluate": [
            st.Page(
                suppliers.render, title="Supplier analytics", icon=":material/local_shipping:", url_path="suppliers"
            ),
            st.Page(
                performance.render, title="Model performance", icon=":material/fact_check:", url_path="performance"
            ),
            st.Page(
                methodology.render,
                title="Data quality and methodology",
                icon=":material/menu_book:",
                url_path="methodology",
            ),
        ],
    }
)
sidebar_notes()
navigation.run()
