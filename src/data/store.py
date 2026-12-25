"""Saving and loading of pipeline outputs."""

import json
from pathlib import Path

import pandas as pd

from src.settings import MODELS, PROCESSED, REPORTS, SYNTHETIC


def _folder(name: str) -> Path:
    # Simulated files live in their own folder so they can never be mistaken for source data.
    return SYNTHETIC if name.startswith("synthetic_") else PROCESSED


def save_table(name: str, table: pd.DataFrame) -> None:
    folder = _folder(name)
    folder.mkdir(parents=True, exist_ok=True)
    table.reset_index(drop=True).to_parquet(folder / f"{name}.parquet", index=False, compression="zstd")


def load_table(name: str) -> pd.DataFrame:
    path = _folder(name) / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} has not been built yet. Run: python scripts/run_pipeline.py")
    return pd.read_parquet(path)


def save_report(name: str, content: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(content, indent=2, default=str) + "\n", encoding="utf-8")


def load_report(name: str) -> dict:
    path = REPORTS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} has not been built yet. Run: python scripts/run_pipeline.py")
    return json.loads(path.read_text(encoding="utf-8"))


def save_xgboost(name: str, model) -> None:
    MODELS.mkdir(exist_ok=True)
    model.get_booster().save_model(MODELS / f"{name}.json")


def load_xgboost(name: str):
    import xgboost

    booster = xgboost.Booster()
    booster.load_model(MODELS / f"{name}.json")
    return booster
