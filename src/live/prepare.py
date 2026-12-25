"""Turn a business's own sales and stock tables into the shapes the forecasting code needs."""

import re

import numpy as np
import pandas as pd

from src.live.connect import DataProblem

MIN_WEEKS = 8
MAX_PRODUCTS = 5000
MAX_WEEKS = 260

GUESSES = {
    "date": ("date", "day", "timestamp", "sold on"),
    "product": ("product", "item", "sku", "description", "name", "article"),
    "quantity": ("quantity", "qty", "units", "sold", "volume"),
    "on_hand": ("on hand", "stock", "available", "inventory", "balance", "closing"),
    "on_order": ("on order", "ordered", "incoming", "pending"),
    "lead_days": ("lead", "delivery days"),
    "pack_size": ("pack", "case", "minimum", "moq"),
}


def guess_column(columns: list[str], role: str) -> str | None:
    """Best matching column name for a role, trying the most specific words first."""
    readable = {column: re.sub(r"[_\-]+", " ", column.lower()) for column in columns}
    for word in GUESSES[role]:
        for column, text in readable.items():
            if text == word:
                return column
        for column, text in readable.items():
            if word in text:
                return column
    return None


def parse_dates(values: pd.Series, day_first: bool = True) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values).dt.normalize()
    text = values.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    # Year-first dates have one reading only, so the day-first choice must not affect them.
    iso = text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").fillna(False).astype(bool)
    result[iso] = pd.to_datetime(text[iso].str.extract(r"^(\d{4}-\d{1,2}-\d{1,2})")[0], errors="coerce")
    result[~iso] = pd.to_datetime(text[~iso], errors="coerce", format="mixed", dayfirst=day_first)
    return result.dt.normalize()


def parse_numbers(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values.astype("string").str.replace(r"[,\s]", "", regex=True), errors="coerce").astype(float)


def product_key(values: pd.Series) -> pd.Series:
    """Match names across files despite differences in case or spacing."""
    return values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()


def clean_sales(
    table: pd.DataFrame, columns: dict[str, str], day_first: bool, today: pd.Timestamp
) -> tuple[pd.DataFrame, list[str]]:
    """Return date, key, product, units and a list of plain-language notes about dropped rows."""
    if len(set(columns.values())) < 3:
        raise DataProblem("Date, product and quantity must be three different columns.")
    sales = pd.DataFrame(
        {
            "date": parse_dates(table[columns["date"]], day_first),
            "product": table[columns["product"]].astype("string").str.strip().replace("", pd.NA),
            "units": parse_numbers(table[columns["quantity"]]),
        }
    )
    sales["key"] = product_key(sales["product"])
    notes = []

    def drop(rows: pd.Series, reason: str) -> None:
        nonlocal sales
        if rows.any():
            notes.append(f"{int(rows.sum()):,} rows left out: {reason}")
            sales = sales[~rows]

    drop(sales["date"].isna(), "the date could not be read")
    drop(sales["product"].isna(), "no product name")
    drop(sales["units"].isna() | np.isinf(sales["units"]), "the quantity is not a number")
    drop(sales["units"] <= 0, "zero or negative quantity, such as returns")
    drop(sales["date"] > today, "the date is in the future")
    if sales.empty:
        raise DataProblem(
            "No usable sales rows were found. Check that the right columns are chosen and the date order is correct."
        )
    if sales["key"].nunique() > MAX_PRODUCTS:
        raise DataProblem(f"The file has more than {MAX_PRODUCTS:,} products. Split it by category or store.")
    return sales, notes


def weekly_matrix(sales: pd.DataFrame) -> pd.DataFrame:
    """Products in rows and weeks in columns, oldest first.

    Weeks are counted back from the last sale date, so every week is complete whichever day the data
    ends on. Weeks before a product's first sale are blank; later weeks without sales are zero.
    """
    last = sales["date"].max()
    ago = (last - sales["date"]).dt.days // 7
    weeks = min((last - sales["date"].min()).days + 1, MAX_WEEKS * 7) // 7  # an incomplete first week is dropped
    if weeks < MIN_WEEKS:
        raise DataProblem(
            f"The sales cover {max(weeks, 0)} full weeks. At least {MIN_WEEKS} are needed to forecast and to check the forecast."
        )
    kept = sales.assign(ago=ago)[ago < weeks]
    matrix = kept.pivot_table(index="key", columns="ago", values="units", aggfunc="sum")
    matrix = matrix.reindex(columns=range(weeks - 1, -1, -1))
    started = matrix.notna().cummax(axis=1)
    matrix = matrix.fillna(0).where(started)
    matrix.columns = pd.DatetimeIndex([last - pd.Timedelta(weeks=int(a)) for a in matrix.columns], name="week_ending")
    return matrix


def clean_stock(
    table: pd.DataFrame, columns: dict[str, str | None], default_lead: int
) -> tuple[pd.DataFrame, list[str]]:
    """One row per product with on_hand, on_order, lead_days and pack_size. Optional columns get defaults."""
    if not columns.get("product") or not columns.get("on_hand") or columns["product"] == columns["on_hand"]:
        raise DataProblem("The stock table needs two different columns: product and stock on hand.")
    stock = pd.DataFrame({"key": product_key(table[columns["product"]])})
    for role, default in (
        ("on_hand", np.nan),
        ("on_order", 0.0),
        ("lead_days", float(default_lead)),
        ("pack_size", 1.0),
    ):
        source = columns.get(role)
        stock[role] = parse_numbers(table[source]).fillna(default) if source else default
    notes = []
    unreadable = stock["on_hand"].isna() | stock["key"].isna()
    if unreadable.any():
        notes.append(f"{int(unreadable.sum()):,} stock rows left out: no product name or the stock is not a number")
        stock = stock[~unreadable]
    negative = stock["on_hand"] < 0
    if negative.any():
        notes.append(f"{int(negative.sum()):,} products have negative stock, which was treated as zero")
    stock["on_hand"] = stock["on_hand"].clip(lower=0)
    stock["on_order"] = stock["on_order"].clip(lower=0)
    stock["lead_days"] = stock["lead_days"].clip(lower=1, upper=365)
    stock["pack_size"] = stock["pack_size"].where(stock["pack_size"] >= 1, 1)
    # The same product in several places is added up; the slowest supplier and largest pack are assumed.
    stock = stock.groupby("key", as_index=False).agg(
        on_hand=("on_hand", "sum"),
        on_order=("on_order", "sum"),
        lead_days=("lead_days", "max"),
        pack_size=("pack_size", "max"),
    )
    return stock, notes
