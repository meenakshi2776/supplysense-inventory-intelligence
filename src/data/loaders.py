"""Read the raw source files into data frames with consistent column names and types."""

import warnings
from pathlib import Path

import pandas as pd

SALES_COLUMNS = {
    "Invoice": "invoice",
    "StockCode": "sku",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "timestamp",
    "Price": "price",
    "CustomerID": "customer_id",
    "Country": "country",
}


def read_sales(path: Path) -> pd.DataFrame:
    import rdata  # only needed when rebuilding from raw data

    with warnings.catch_warnings():
        # rdata has no POSIXct constructor; the epoch seconds it returns are converted below.
        warnings.simplefilter("ignore")
        raw = rdata.read_rda(path)["onlineretail2"]
    sales = raw.rename(columns=SALES_COLUMNS).reset_index(drop=True)
    sales["timestamp"] = pd.to_datetime(sales["timestamp"], unit="s")
    for column in ("invoice", "sku", "description", "country"):
        sales[column] = sales[column].astype("string").str.strip()
    sales["sku"] = sales["sku"].str.upper()
    return sales


SUPPLIER_COLUMNS = {
    "Country": "country",
    "Fulfill Via": "fulfil_via",
    "Vendor INCO Term": "inco_term",
    "Shipment Mode": "shipment_mode",
    "PO Sent to Vendor Date": "po_sent",
    "Scheduled Delivery Date": "scheduled",
    "Delivered to Client Date": "delivered",
    "Product Group": "product_group",
    "Vendor": "vendor",
    "Line Item Quantity": "quantity",
    "Line Item Value": "value_usd",
}


def read_supplier(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="utf-8-sig")
    return raw.rename(columns=SUPPLIER_COLUMNS)[list(SUPPLIER_COLUMNS.values())]
