import io
import urllib.request
from email.message import Message

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.live import connect
from src.live.connect import DataProblem, read_file, sheet_csv_url
from src.live.forecast import METHODS, backtest, forecast, recent_changes, shortage_chance
from src.live.prepare import clean_sales, clean_stock, guess_column, parse_dates, weekly_matrix

SHEET = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
COLUMNS = {"date": "Date", "product": "Item", "quantity": "Qty"}
TODAY = pd.Timestamp("2026-12-25")


def sales_table(weeks=30, items=("Rice", "Oil"), per_day=5):
    dates = pd.date_range(end="2026-12-24", periods=weeks * 7)
    return pd.concat(
        [pd.DataFrame({"Date": dates.strftime("%d/%m/%Y"), "Item": item, "Qty": str(per_day)}) for item in items],
        ignore_index=True,
    )


@pytest.mark.parametrize(
    "link, tab",
    [(f"{SHEET}/edit#gid=42", "42"), (f"{SHEET}/edit?gid=7#gid=7", "7"), (f"{SHEET}/edit?usp=sharing", None)],
)
def test_sheet_link_becomes_csv_export(link, tab):
    assert sheet_csv_url(link) == f"{SHEET}/export?format=csv" + (f"&gid={tab}" if tab else "")


@pytest.mark.parametrize(
    "link",
    [
        "http://localhost:8501/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "https://docs.google.com.evil.example/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "https://user@docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "file:///etc/passwd",
        "hello",
    ],
)
def test_only_google_sheets_can_be_fetched(link):
    with pytest.raises(DataProblem, match="not a Google Sheets link"):
        sheet_csv_url(link)


def test_redirects_leave_google_only_with_an_explanation():
    handler, request = connect._GoogleOnlyRedirects(), urllib.request.Request(SHEET)
    allowed = handler.redirect_request(
        request, None, 307, "", Message(), "https://doc-0c-sheets.googleusercontent.com/export/x"
    )
    assert allowed.host.endswith("googleusercontent.com")
    for target in (
        "https://accounts.google.com/ServiceLogin",
        "http://169.254.169.254/latest",
        "https://googleusercontent.com.evil.example/",
    ):
        with pytest.raises(DataProblem, match="private"):
            handler.redirect_request(request, None, 302, "", Message(), target)


def test_files_in_common_formats_are_read():
    frame = pd.DataFrame({"Date": ["2026-01-05"], "Item": ["Café"], "Qty": [3]})
    book = io.BytesIO()
    frame.to_excel(book, index=False)
    contents = {
        "a.xlsx": book.getvalue(),
        "b.csv": frame.to_csv(index=False).encode("utf-8-sig"),
        "c.csv": frame.to_csv(index=False, sep=";").encode("cp1252"),
    }
    for name, content in contents.items():
        assert read_file(content, name)["Item"].tolist() == ["Café"], name
    with pytest.raises(DataProblem):
        read_file(b"", "empty.csv")
    with pytest.raises(DataProblem):
        read_file(b"not a workbook", "broken.xlsx")


def test_dates_follow_the_chosen_order_but_iso_dates_never_flip():
    values = pd.Series(["03/04/2026", "2026-04-03", "2026-04-03 18:30:00", "nonsense"])
    assert parse_dates(values, True).dt.strftime("%Y-%m-%d").tolist()[:3] == ["2026-04-03"] * 3
    assert parse_dates(values, False).dt.strftime("%Y-%m-%d").tolist()[:3] == ["2026-03-04", "2026-04-03", "2026-04-03"]
    assert parse_dates(values).isna().tolist() == [False, False, False, True]


def test_column_guesses():
    columns = ["Invoice Date", "Item_Name", "Qty Sold", "On order", "Stock on hand"]
    assert [guess_column(columns, role) for role in ("date", "product", "quantity", "on_order", "on_hand")] == columns
    assert guess_column(["a", "b"], "date") is None


def test_unusable_rows_are_dropped_and_reported():
    table = pd.DataFrame(
        {
            "Date": ["01/12/2026", "bad", "02/12/2026", "03/12/2026", "04/12/2026", "01/01/2099"],
            "Item": [" rice ", "Rice", None, "RICE", "Rice", "Rice"],
            "Qty": ["1,200", "1", "1", "-4", "x", "1"],
        }
    )
    sales, notes = clean_sales(table, COLUMNS, True, TODAY)
    assert sales["units"].tolist() == [1200] and sales["key"].tolist() == ["rice"]
    assert len(notes) == 5


def test_weeks_are_complete_whichever_day_the_data_ends():
    for end in ("2026-12-21", "2026-12-24"):
        dates = pd.date_range(end=end, periods=9 * 7 + 3)
        matrix = weekly_matrix(pd.DataFrame({"date": dates, "key": "a", "units": 1.0}))
        assert matrix.loc["a"].tolist() == [7.0] * 9 and matrix.columns[-1] == pd.Timestamp(end)


def test_new_products_are_blank_before_their_first_sale_and_zero_after():
    old = pd.DataFrame({"date": pd.date_range(end="2026-12-24", periods=70), "key": "old", "units": 1.0})
    new = pd.DataFrame({"date": [pd.Timestamp("2026-12-08")], "key": "new", "units": 6.0})
    row = weekly_matrix(pd.concat([old, new])).loc["new"]
    assert row.isna().sum() == 7 and row.dropna().tolist() == [6, 0, 0]


def test_short_history_is_refused():
    sales, _ = clean_sales(sales_table(weeks=5), COLUMNS, True, TODAY)
    with pytest.raises(DataProblem, match="At least 8"):
        weekly_matrix(sales)


def test_backtest_methods_never_see_the_future():
    rng = np.random.default_rng(0)
    values = rng.poisson(20, (3, 100)).astype(float)
    changed = values.copy()
    changed[:, 80:] = 9999
    for name, (_, method) in METHODS.items():
        np.testing.assert_array_equal(method(values[:, :80]), method(changed[:, :80]), err_msg=name)
        assert method(values[:, :80]).shape == (3, 4)


def test_yearly_method_wins_on_strongly_seasonal_sales():
    weeks = pd.date_range("2024-06-02", periods=130, freq="W")
    season = 100 + 90 * np.sin(2 * np.pi * np.arange(130) / 52)
    _, _, scores, chosen = forecast(pd.DataFrame([season, season * 2], index=["a", "b"], columns=weeks), 0.1)
    assert chosen == "Same weeks last year" and scores["wape"].iloc[0] < 0.15


def test_yearly_method_needs_a_year_of_history():
    matrix = pd.DataFrame(np.full((1, 30), 5.0), index=["a"], columns=pd.date_range("2026-01-04", periods=30, freq="W"))
    scores, _ = backtest(matrix)
    assert "Same weeks last year" not in scores["method"].tolist() and (scores["wape"] == 0).all()


def test_stock_table_defaults_and_repairs():
    table = pd.DataFrame({"Item": ["Rice", "rice ", "Oil", "Salt"], "Stock": ["10", "5", "-3", "?"]})
    stock, notes = clean_stock(
        table, {"product": "Item", "on_hand": "Stock", "on_order": None, "lead_days": None, "pack_size": None}, 9
    )
    stock = stock.set_index("key")
    assert stock.loc["rice", "on_hand"] == 15 and stock.loc["oil", "on_hand"] == 0
    assert set(stock["lead_days"]) == {9} and set(stock["pack_size"]) == {1} and len(notes) == 2


def test_shortage_chance_moves_with_stock():
    plan = pd.DataFrame(
        {"lead_days": 7.0, "daily_forecast": 10.0, "weekly_error_rmse": 20.0, "position": [0.0, 70.0, 500.0]}
    )
    chance = shortage_chance(plan, 1.0)
    assert chance[0] > 0.99 and chance[1] == pytest.approx(0.5) and chance[2] < 0.01


def test_recent_spike_is_reported():
    values = np.full((2, 20), 30.0)
    values[1, -1] = 300
    changes = recent_changes(pd.DataFrame(values, index=["steady", "spike"]), 3.0, 5)
    assert changes["key"].tolist() == ["spike"] and changes["typical"].iloc[0] == pytest.approx(30)


def page():
    return AppTest.from_string("from app.views import own_data\nown_data.render()", default_timeout=60).run()


def metric(view, label):
    return next(m.value for m in view.metric if m.label == label)


def test_page_starts_with_guidance_and_runs_the_sample():
    view = page()
    assert not view.exception and "Add your sales data" in view.info[0].value
    view.button_group(key="own_source").set_value("Try sample data").run()
    assert not view.exception and not view.error
    assert metric(view, "Products") == "12" and metric(view, "Products to order now") != "Add stock"


def test_linked_sheet_is_read_once_then_again_on_request(monkeypatch):
    calls = []

    def fake(link):
        calls.append(link)
        return sales_table(per_day=len(calls) * 5)

    monkeypatch.setattr("app.views.own_data.read_sheet", fake)
    view = page()
    view.button_group(key="own_source").set_value("Google Sheet (live)").run()
    view.text_input(key="own_sales_link").set_value(SHEET).run()
    assert not view.exception and not view.error
    first = metric(view, "Forecast, next 4 weeks")
    view.slider(key="own_service").set_value(90).run()
    assert len(calls) == 1
    view.button(key="own_refresh").click().run()
    assert len(calls) == 2 and metric(view, "Forecast, next 4 weeks") != first


def test_private_sheet_shows_a_fixable_message(monkeypatch):
    def refuse(link):
        raise DataProblem("The sheet is private")

    monkeypatch.setattr("app.views.own_data.read_sheet", refuse)
    view = page()
    view.button_group(key="own_source").set_value("Google Sheet (live)").run()
    view.text_input(key="own_sales_link").set_value(SHEET).run()
    assert not view.exception and view.error[0].value == "The sheet is private"
