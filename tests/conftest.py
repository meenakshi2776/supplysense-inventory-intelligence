import numpy as np
import pandas as pd
import pytest

from src.settings import load_config


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def panel():
    """Three made-up products over 90 weeks with a seasonal pattern and some quiet weeks."""
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2009-12-13", periods=90, freq="W-SUN")
    rows = []
    for number, level in enumerate((20, 60, 150)):
        season = 1 + 0.4 * np.sin(2 * np.pi * np.arange(90) / 52)
        units = rng.poisson(level * season).astype(float)
        units[rng.random(90) < 0.1] = 0
        orders = np.where(units > 0, np.maximum(units // 10, 1), 0)
        rows.append(
            pd.DataFrame(
                {
                    "sku": f"1000{number}",
                    "week": weeks,
                    "units": units,
                    "revenue": units * 2.0,
                    "orders": orders,
                    "largest_order": np.where(units > 0, np.ceil(units / 3), 0),
                    "price": 2.0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="session")
def categories():
    return pd.Series({"10000": "Garden", "10001": "Kitchen", "10002": "Garden"})


@pytest.fixture
def raw_sales():
    """Hand-written transactions covering every cleaning rule."""
    columns = ["invoice", "sku", "description", "quantity", "timestamp", "price", "customer_id", "country"]
    rows = [
        ("1", "10001", "RED MUG", 5, "2011-01-03 10:00", 2.0, 11.0, "UK"),
        ("1", "10001", "RED MUG", 5, "2011-01-03 10:00", 2.0, 11.0, "UK"),  # exact duplicate
        ("2", "10001", "RED MUG", 900, "2011-01-04 09:00", 2.0, 12.0, "UK"),  # cancelled two days later
        ("C3", "10001", "RED MUG", -900, "2011-01-06 09:00", 2.0, 12.0, "UK"),
        ("4", "10001", "RED MUG", 40, "2011-01-04 09:00", 2.0, 13.0, "UK"),  # cancelled the following week
        ("C5", "10001", "RED MUG", -40, "2011-01-12 09:00", 2.0, 13.0, "UK"),
        ("6", "POST", "POSTAGE", 1, "2011-01-04 09:00", 9.0, 13.0, "UK"),  # not a product
        ("7", "10001", "damaged", -30, "2011-01-05 09:00", 0.0, np.nan, "UK"),  # write-off
        ("8", "10002A", None, 3, "2011-01-05 09:00", 4.0, np.nan, "UK"),  # missing name and customer
    ]
    data = pd.DataFrame(rows, columns=columns)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    for column in ("invoice", "sku", "description", "country"):
        data[column] = data[column].astype("string")
    return data
